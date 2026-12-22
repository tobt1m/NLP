from pathlib import Path
import os, json, re, copy
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from datetime import date, timedelta
from calendar import monthrange
from functools import lru_cache
import joblib
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from pymorphy3 import MorphAnalyzer
from types import SimpleNamespace
from collections import Counter
from rapidfuzz import process as rf_process
from rapidfuzz.distance import OSA, Levenshtein
from catboost import CatBoostClassifier
from sklearn.preprocessing import normalize as unit_rows

DATA = Path(__file__).resolve().parent
MODELS = DATA / "Веса"

ROLES = ["executors", "reviewers", "watchers"]
SLOTS = ROLES + ["groups", "companies", "start", "deadline", "title"]
FIELDS = ["title", "companies", "groups", *ROLES, "start", "deadline", "tags", "actions", "priority"]
LABELS = ["O"] + [f"{p}-{k}" for k in SLOTS for p in "BI"]
ACTIONS = ["O", "B-actions", "I-actions"]
NAMES = dict(zip(FIELDS, ["Название","Компании","Группы","Исполнители","Проверяющие","Наблюдатели","Начало",
                          "Дедлайн","Теги","Чек-лист","Приоритет"]))


def normalize(s):
    return s.casefold().replace("ё", "е")


def read_json(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def lookup(entries):
    index = {}
    for name, aliases in entries.items():
        for alias in aliases:
            key = normalize(alias)
            if index.setdefault(key, name) != name:
                raise ValueError(f"Неоднозначное название {key}")
    return index

TAGS = read_json("Теги")
PEOPLE = read_json("Сотрудники")
BOARDS = read_json("Доски")
CAL = read_json("Календарь")
FULL = {p["name"]: p["full"] for p in PEOPLE}
ALIASES = lookup({p["name"]: p["aliases"] for p in PEOPLE})
DEPARTMENTS = BOARDS["boards"]
UNITS = lookup(BOARDS["unit_aliases"])
GROUPS = lookup(BOARDS["groups"])
assert not GROUPS.keys() & UNITS.keys() and set(UNITS.values()) <= set(GROUPS.values())
GROUPS.update(UNITS)
COMPANIES = lookup(BOARDS["companies"])
# Составное название из справочника занимает одну позицию в разметке.
company_forms = sorted((key for key in COMPANIES if " " in key),key=len,reverse=True)
company_pattern = "|".join(re.escape(k) for k in company_forms)
TOKEN = re.compile(rf"(?<![\w-])(?:{company_pattern})(?![\w-])|"
                   r"\d{1,2}[./]\d{1,2}(?:[./]\d{4})?|\w+(?:-\w+)*|[^\s\w]", re.IGNORECASE)


def words(s):
    return TOKEN.findall(" ".join(s.split()).replace("‑","-").replace("‐","-"))


def company_name(value):
    key = normalize(" ".join(words(value)))
    return COMPANIES.get(key,value)

VOCAB = {alias: label for catalog, label in [(ALIASES,"Сотрудник"), (COMPANIES,"Предприятие"),
                                             (GROUPS,"Коллектив")] for alias in catalog}


def model_tokens(tokens):
    result = []
    for i,t in enumerate(tokens):
        key = normalize(t)
        if key in UNITS and not is_address(tokens,i):
            result.append(t)
        else:
            result.append(VOCAB.get(key,t))
    return result


def topic_tokens(tokens):
    return [t if normalize(t) in GROUPS and masked!=t else masked
            for t, masked in zip(tokens, model_tokens(tokens))]


def encoder_tokens(tokens):
    return [f"{masked} {t}" if normalize(t) in GROUPS and masked!=t else masked
            for t, masked in zip(tokens, model_tokens(tokens))]


def spans(labels):
    result = []
    for i,tag in enumerate(labels):
        if tag=="O":
            continue
        prefix, kind = tag.split("-",1)
        if prefix=="I" and result and result[-1][0]==kind and result[-1][2]==i:
            result[-1] = (kind,result[-1][1],i+1)
        else:
            result.append((kind,i,i+1))
    return result


def chunk(tokens):
    return re.sub(r"\s+([,.:;!?])",r"\1"," ".join(tokens)).strip(" ,.!?;:")


def unique(values):
    return list(dict.fromkeys(values))


def calendar_date(phrase, reference):
    key = normalize(phrase).strip()
    day = date.fromisoformat(reference)
    if key in CAL["offset"]:
        return (day + timedelta(days=CAL["offset"][key])).isoformat()
    if key in CAL["weekday"]:
        delta = (CAL["weekday"][key] - day.weekday()) % 7 or 7
        return (day + timedelta(days=delta)).isoformat()
    if key in CAL["month_end"]:
        return day.replace(day=monthrange(day.year, day.month)[1]).isoformat()
    parts = re.split(r"[./ ]+", key)
    if len(parts) in (2, 3):
        try:
            month = int(CAL["months"].get(parts[1], parts[1]))
            year = int(parts[2]) if len(parts)==3 else day.year
            value = date(year, month, int(parts[0]))
            if len(parts)==2 and value < day:
                value = value.replace(year=year+1)
            return value.isoformat()
        except (ValueError, OverflowError):
            pass
    return phrase


def participants(board="Общая", company="", companies=()):
    if board not in DEPARTMENTS:
        raise ValueError("Доступные доски — " + ", ".join(DEPARTMENTS))
    company = company_name(company)
    if company and company not in BOARDS["companies"]:
        raise ValueError("Компании — " + ", ".join(BOARDS["companies"]))
    scope = {company_name(org) for org in companies} if companies else set(BOARDS["companies"])
    if company:
        scope &= {company}
    return [p for p in PEOPLE if p["job"] in DEPARTMENTS[board]
            and scope.intersection(p["companies"])]


def members(groups, companies, board="Общая", company=""):
    return [p["name"] for p in participants(board, company, companies)
            if set(groups).intersection((p["job"], p.get("department"), "Вся доска"))]


def catalog_spans(tokens, labels):
    """Составные названия среди выделенных моделью фрагментов."""
    result = []
    for key, i, j in spans(labels):
        if key == "groups" and result and result[-1][0] == key and result[-1][2] == i:
            start = result[-1][1]
            if normalize(chunk(tokens[start:j])) in GROUPS:
                result[-1] = (key, start, j)
                continue
        result.append((key, i, j))
    return result


def from_labels(tokens, slot_tags, step_tags, tags, urgent, reference, board="Общая", company=""):
    card = dict(title="", companies=[], groups=[], executors=[], reviewers=[], watchers=[],
                start="", deadline="", tags=tags, priority="Срочный" if urgent else "Обычный")
    for key, i, j in catalog_spans(tokens, slot_tags):
        phrase = chunk(tokens[i:j])
        if key in ROLES:
            card[key].extend(ALIASES.get(normalize(t), t) for t in tokens[i:j])
        elif key in ("groups", "companies"):
            index = GROUPS if key == "groups" else COMPANIES
            card[key].append(index.get(normalize(phrase), phrase))
        elif key == "title" and not card[key]:
            card[key] = phrase
        elif key in ("start", "deadline") and not card[key]:
            card[key] = calendar_date(phrase, reference)
    card["executors"].extend(members(card["groups"], card["companies"], board, company))
    for key in [*ROLES, "companies", "groups"]:
        card[key] = unique(card[key])
    card["actions"] = [chunk(tokens[i:j]) for _,i,j in spans(step_tags)]
    return card

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BASE = MODELS / "rubert"
torch.set_num_threads(min(4, torch.get_num_threads()))


@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained(BASE, local_files_only=True)


def encode(sentences):
    batch = tokenizer()([encoder_tokens(s) for s in sentences], is_split_into_words=True, padding=True, return_tensors="pt")
    if batch.input_ids.shape[1] > 1024:
        raise ValueError("Разделите длинное сообщение на несколько поручений.")
    indices = []
    width = max(map(len, sentences))
    for i, words in enumerate(sentences):
        positions = [batch.word_to_tokens(i,j).start for j in range(len(words))]
        indices.append(positions + [-1]*(width-len(words)))
    return batch.input_ids, batch.attention_mask, torch.tensor(indices)


def rubert():
    return AutoModel.from_pretrained(BASE, local_files_only=True)


def checkpoint(name, directory=MODELS):
    return torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)


def token_states(encoder, ids, mask, positions):
    hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    index = positions.clamp(min=0).unsqueeze(-1).expand(-1, -1, hidden.size(-1))
    return hidden.gather(1, index)


class TaskBert(nn.Module):
    def __init__(self, frozen=False, dropout=0.):
        super().__init__()
        self.encoder = rubert()
        self.encoder.requires_grad_(not frozen)
        self.dropout = nn.Dropout(dropout)
        size = self.encoder.config.hidden_size
        self.heads = nn.ModuleList([nn.Linear(size,len(LABELS)), nn.Linear(size,len(ACTIONS)),
                                    nn.Linear(size,len(TAGS)+1)])
        self.norm = nn.LayerNorm(size, elementwise_affine=False)

    def features(self, ids, mask, positions):
        return self.norm(token_states(self.encoder, ids, mask, positions))

    def classify(self, hidden, positions):
        hidden = self.dropout(hidden)
        mask = (positions>=0).unsqueeze(-1)
        pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
        return self.heads[0](hidden), self.heads[1](hidden), self.heads[2](pooled)


@lru_cache(maxsize=2)
def load(name, directory=MODELS):
    frozen = name=="frozen"
    model = TaskBert()
    params = checkpoint(name, directory)
    if params["tags"]!=TAGS:
        raise ValueError("Состав тегов изменился. Проверьте файлы весов.")
    (model.heads if frozen else model).load_state_dict(params["state"])
    return model.to(DEVICE).eval().requires_grad_(False)


@torch.inference_mode()
def predict_batch(model, sentences):
    ids, mask, pos = (v.to(DEVICE) for v in encode(sentences))
    slots,steps,classes = model.classify(model.features(ids,mask,pos),pos)
    outputs = []
    for words,s,a,c in zip(sentences,slots.argmax(-1).tolist(),steps.argmax(-1).tolist(),classes.sigmoid().tolist()):
        outputs.append(([LABELS[j] for j in s[:len(words)]], [ACTIONS[j] for j in a[:len(words)]],
                        np.array(c[:-1]), bool(c[-1] > .5)))
    return outputs

METHODS = {
    "classic": "CRF + TF-IDF",
    "morph": "CRF + морфология",
    "frozen": "RuBERT · заморожен",
    "tuned": "RuBERT · дообучен",
    "blend": "Ансамбль",
}


@lru_cache(maxsize=1)
def analyzer():
    return MorphAnalyzer()


@lru_cache(maxsize=32000)
def morphology(token):
    parsed = analyzer().parse(token)
    # Варианты морфологического разбора для CRF.
    shapes = sorted({(str(p.tag.POS), str(p.tag.mood), str(p.tag.case)) for p in parsed})
    return parsed[0].normal_form, "|".join("/".join(t) for t in shapes)


def token_features(tokens, morph=False):
    words_lc = [normalize(t) for t in model_tokens(tokens)]
    analyses = [morphology(t) for t in words_lc] if morph else []
    rows = []
    for i, token in enumerate(words_lc):
        row = dict(word=token, titlecase=tokens[i].istitle(), number=token.isdigit(),
                   suffix=token[-3:], ending=token[-2:], prefix=token[:3],
                   punctuation=not token[0].isalnum(), first=i == 0, last=i == len(tokens)-1)
        if morph:
            row["relative"] = i / max(1,len(tokens)-1)
            row["from_start"] = 1 / (i+1)
            row["from_end"] = 1 / (len(tokens)-i)
            row["prefix_length"] = str(min(i, 16))
            row["suffix_length"] = str(min(len(tokens)-i-1, 8))
        for offset in range(-3, 3):
            j = i + offset
            inside = 0 <= j < len(tokens)
            if offset:
                row[f"word{offset}"] = words_lc[j] if inside else "_"
            if morph:
                lemma, shape = analyses[j] if inside else ("_", "_")
                row[f"lemma{offset}"] = lemma
                row[f"shape{offset}"] = shape
                if abs(offset) == 1:
                    row[f"pair{offset}"] = analyses[i][1] + "|" + shape
                    row[f"edge{offset}"] = analyses[i][1] + "|" + lemma
        rows.append(row)
    return rows


def classification_text(text, morph):
    text = " ".join(topic_tokens(words(text)))
    if morph:
        return " ".join(morphology(t)[0] for t in words(normalize(text)))
    return normalize(text)


@lru_cache(maxsize=2)
def load_crf(name, directory=MODELS):
    bundle = joblib.load(directory / f"{name}.joblib")
    if bundle["tags"] != TAGS or bundle["name"] != name:
        raise ValueError("Проверьте совместимость весов и справочника тегов.")
    return bundle["estimators"]


def raw_predict(name, texts, model=None):
    if name == "blend":
        return blended_predict(texts,model)
    if name not in METHODS:
        raise ValueError("Неизвестная модель")
    tokens = [words(text) for text in texts]
    if name in ("classic", "morph"):
        morph = name == "morph"
        models, vec, classifier = model if model is not None else load_crf(name)
        x = [token_features(seq, morph) for seq in tokens]
        tf = vec.transform([classification_text(text, morph) for text in texts])
        prob = classifier.predict_proba(tf)
        if morph:
            joint = models[0].predict(x)
            slots = [[pair.split("|")[0] for pair in seq] for seq in joint]
            steps = [[pair.split("|")[1] for pair in seq] for seq in joint]
        else:
            slots, steps = [model.predict(x) for model in models]
        return list(zip(slots, steps, prob[:, :-1], prob[:, -1] >= .5))
    if model is None:
        model = load(name)
    out = []
    for i in range(0, len(tokens), 24):
        out.extend(predict_batch(model, tokens[i:i+24]))
    return out


def predict_many(name, rows, threshold=None, model=None, use_e5_tags=True):
    texts = [r["text"].strip() for r in rows]
    if name=="blend":
        model = load_blend() if model is None else model
        if "name_model" in model:
            texts = restore_names(texts,model["name_model"])
    if any(not words(s) for s in texts):
        raise ValueError("Введите текст поручения.")
    if name=="blend":
        return final_blend(rows,texts,blended_predict(texts,model),model,use_e5_tags)
    if threshold is None:
        threshold = load_models().thresholds[name]
    output = []
    for text, row, (slots, steps, prob, urgent) in zip(texts, rows, raw_predict(name, texts, model), strict=True):
        tags = [tag for tag, p in zip(TAGS, prob, strict=True) if p >= threshold]
        card = from_labels(words(text), slots, steps, tags, urgent, row["date"], row.get("board", "Общая"), row.get("company", ""))
        output.append((card, list(slots), list(steps)))
    return output


def semantic_features(texts, encoder):
    vectors = []
    for i in range(0, len(texts), 48):
        fields = tokenizer()(texts[i:i+48], padding=True, truncation=True,
                             max_length=1024, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            encoded = encoder(**fields).last_hidden_state
            mask = fields.attention_mask.unsqueeze(-1)
            mean = (encoded * mask).sum(1) / mask.sum(1)
            vectors.append(torch.cat([encoded[:,0], mean], dim=1).cpu().numpy())
    return np.vstack(vectors)


def topic_texts(texts):
    return [" ".join(topic_tokens(words(t))) for t in texts]


def lexical_features(texts):
    return [" ".join(morphology(w)[0] for w in words(normalize(t))) for t in texts]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True),1e-8)


def projection(texts, config):
    strings = topic_texts(texts)
    encoded = semantic_features(strings, load("frozen").encoder)
    x = unit(encoded-config["center"])
    z = config["vec"].transform(lexical_features(strings))
    return x @ config["semantic"] + z @ config["lexical"]


@lru_cache(maxsize=1)
def load_blend():
    config = joblib.load(MODELS/"blend.joblib")
    if config["tags"] != TAGS:
        raise ValueError("Проверьте порядок тегов.")
    return config


def crf_emissions(name, sentences, pairs):
    models = load_crf(name)[0]
    x = [token_features(seq, name=="morph") for seq in sentences]
    def layer(model, labels):
        return np.array([[dist.get(t,0) for t in labels]
                         for seq in model.predict_marginals(x) for dist in seq], dtype=np.float32)
    if name=="morph":
        return layer(models[0], [s+"|"+a for s,a in pairs])
    return layer(models[0], [s for s,a in pairs]) * layer(models[1], [a for s,a in pairs])


@torch.inference_mode()
def neural_emissions(sentences, pairs, model=None):
    if model is None:
        model = load("tuned")
    si = [LABELS.index(s) for s,a in pairs]
    ai = [ACTIONS.index(a) for s,a in pairs]
    values = []
    for i in range(0,len(sentences),32):
        ids,mask,pos = (v.to(DEVICE) for v in encode(sentences[i:i+32]))
        s,a,_ = model.classify(model.features(ids,mask,pos),pos)
        prob = s.softmax(-1)[:,:,si] * a.softmax(-1)[:,:,ai]
        values.append(prob.cpu().numpy()[pos.cpu().numpy()>=0])
    return np.concatenate(values)


def log_scores(sentences, config):
    pairs = config["pairs"]
    values = []
    for name in config["components"]:
        prob = (neural_emissions(sentences,pairs) if name=="tuned"
                else crf_emissions(name,sentences,pairs))
        values.append(np.log(np.maximum(prob,1e-9)))
    return values


def best_paths(emissions, lengths, config, strength):
    # Алгоритм Витерби для последовательностей разной длины.
    first, transitions, last = [strength * v for v in config["transition_logs"]]
    offsets = np.cumsum([0]+lengths[:-1])
    state = emissions[offsets] + first
    history = []
    lengths = np.asarray(lengths)
    for t in range(1,max(lengths)):
        idx = np.flatnonzero(lengths>t)
        scores = state[idx,:,None] + transitions[None,:,:]
        parents = scores.argmax(1)
        state[idx] = scores.max(1) + emissions[offsets[idx]+t]
        history.append((idx,parents))
    path = np.empty(len(emissions),dtype=int)
    tail = (state+last).argmax(1)
    for t in range(len(history),0,-1):
        idx,parents = history[t-1]
        path[offsets[idx]+t] = tail[idx]
        tail[idx] = parents[np.arange(len(idx)),tail[idx]]
    path[offsets] = tail
    return path


def order_scores(sentences, config):
    labels = [s+"|"+a for s,a in config["pairs"]]
    probs = config["order_model"].predict_marginals([token_features(seq,True) for seq in sentences])
    values = [[dist.get(t,0) for t in labels] for seq in probs for dist in seq]
    return np.log(np.maximum(np.asarray(values,dtype=np.float32),1e-9))


def combine_tokens(channels, weights):
    return sum(w*x for w,x in zip(weights,channels,strict=True))


@lru_cache(maxsize=32000)
def word_shape(token):
    p = analyzer().parse(normalize(token))[0].tag
    return f"{p.POS or token}/{p.mood}/{p.case}"


def brief_docs(sentences):
    docs = []
    for seq in sentences:
        masked = model_tokens(seq)
        shapes = [word_shape(t) for t in masked]
        docs.append([" ".join(masked), " ".join(s.split("/")[0] for s in shapes), " ".join(shapes)])
    return np.asarray(docs,dtype=object)


def brief_scores(sentences, model):
    docs = brief_docs(sentences)
    return model["selector"].decision_function(docs)


def brief_labels(sentences, model):
    sequences = model["crf"].predict([token_features(seq,True) for seq in sentences])
    return [tuple(map(list,zip(*(label.split("|") for label in seq)))) for seq in sequences]


def select_structure(sentences, base, config):
    if "brief" not in config:
        return base
    model = config["brief"]
    chosen = np.flatnonzero(brief_scores(sentences,model) >= model["cutoff"])
    result = list(base)
    if len(chosen):
        labels = brief_labels([sentences[i] for i in chosen],model)
        for i,pred in zip(chosen,labels,strict=True):
            result[i] = pred
    return result


def joint_labels(texts, config):
    sentences = [words(s) for s in texts]
    lengths = [len(s) for s in sentences]
    channels = log_scores(sentences,config)
    if "order_model" in config:
        channels.append(order_scores(sentences,config))
        combined = combine_tokens(channels,config["order_weights"])
    else:
        combined = combine_tokens(channels,config["token_weights"])
    path = best_paths(combined,lengths,config,config["strength"])
    result = []
    for seq in np.split(path,np.cumsum(lengths)[:-1]):
        slots,steps = zip(*(config["pairs"][i] for i in seq))
        result.append((list(slots),list(steps)))
    return refine_labels(sentences,select_structure(sentences,result,config),config)


def role_texts(texts):
    jobs = {p["name"]: p["job"] for p in PEOPLE}
    def convert(text):
        tokens = words(text)
        return " ".join(jobs.get(ALIASES.get(normalize(t)), masked)
                        for t, masked in zip(tokens, topic_tokens(tokens)))
    return [convert(t) for t in texts]


def margin_features(scores, relative):
    columns = [scores]
    if relative:
        # Разность с максимальной оценкой среди остальных тегов.
        top = np.partition(scores,-2,axis=1)[:,-2:]
        competitor = np.where(scores == top[:,1:], top[:,:1], top[:,1:])
        columns.append(scores - competitor)
    return np.stack(columns, axis=-1).reshape(-1,len(columns))


def svm_tags(texts, bundle):
    prepare = role_texts if bundle["roles"] else topic_texts
    x = bundle["vec"].transform(lexical_features(prepare(texts)))
    scores = bundle["svm"].decision_function(x)
    features = margin_features(scores,bundle["relative"])
    return bundle["calibration"].predict_proba(features)[:,1].reshape(scores.shape)


def base_tag_scores(texts,config,raw):
    values = config["projection_weight"] * projection(texts,config)
    for name,w in config["weights"].items():
        values += w * np.array([r[2] for r in raw[name]])
    return values


def classifier_scores(config,raw):
    total = sum(config["weights"].values())
    return sum((w/total)*np.array([r[2] for r in raw[m]]) for m,w in config["weights"].items())


def reference_tags(texts,config,raw):
    weight = config["svm_weight"]
    if weight:
        score = svm_tags(texts,config["svm"])
        if weight == 1:
            return score
        return (1-weight)*classifier_scores(config,raw) + weight*score
    return base_tag_scores(texts,config,raw)


def calibration_features(channels,relative):
    return np.hstack([margin_features(s,relative) for s in channels])


def multi_scores(texts,config,raw):
    weight = config["tag_weight"]
    if not weight:
        return reference_tags(texts,config,raw)
    strings = lexical_features(topic_texts(texts))
    channels = [model.decision_function(strings) for model in config["tag_models"]]
    x = calibration_features(channels,config["tag_relative"])
    prob = config["tag_calibrator"].predict_proba(x)[:,1].reshape(len(texts),len(TAGS))
    if weight == 1:
        return prob
    return (1-weight)*classifier_scores(config,raw) + weight*prob


def tag_inputs(texts, streams, counts):
    length = np.log1p([len(words(s)) for s in texts])[:,None]
    features = [np.broadcast_to(length, streams[0].shape)]
    for scores in streams:
        features.append(scores)
        features.append(margin_features(scores,True)[:,1].reshape(scores.shape))
    features = np.stack(features,axis=-1).reshape(-1,len(features))
    return np.hstack([features,np.repeat(counts,len(TAGS),axis=0)])


def balanced_scores(texts,config,encoder=None):
    model = config["balanced"]
    topics = topic_texts(texts)
    roles = role_texts(texts)
    counts = model["count"].predict_proba(topics)
    streams = []
    for key,docs in [("individual",roles),("mixed",topics)]:
        strings = lexical_features(docs)
        streams.extend(m.decision_function(strings) for m in model[key])
    if "coef" in model:
        embeddings = semantic_features(roles, load("frozen").encoder if encoder is None else encoder)
        streams.append(unit(embeddings-model["center"]) @ model["coef"])
    x = tag_inputs(texts,streams,counts)
    return model["boost"].predict_proba(x)[:,1].reshape(len(texts),len(TAGS))


def tag_components(texts,config,raw,encoder=None):
    confidence = config["balanced"]["gate"].predict_proba(topic_texts(texts))[:,1:]
    return multi_scores(texts,config,raw),balanced_scores(texts,config,encoder),confidence


def mix_scores(previous,learned,confidence,weight,scale,threshold,prior_threshold):
    # Сравниваем отклонения от порогов двух ансамблей.
    main = weight*learned+(1-weight)*previous-threshold
    reference = previous-prior_threshold
    return main + confidence*scale*(reference-main)


def combined_tags(texts,config,raw,encoder=None):
    return mix_scores(*tag_components(texts,config,raw,encoder),config["balance_weight"],
                      config["gate_scale"],config["balance_threshold"],config["multi_threshold"])


def blended_predict(texts,config=None):
    config = load_blend() if config is None else config
    names = dict.fromkeys([config["priority"], *config["weights"]])
    raw = {m:raw_predict(m,texts) for m in names}
    values = combined_tags(texts,config,raw)
    structure = joint_labels(texts,config)
    priority = raw[config["priority"]]
    return [(s,a,tags,u[3]) for (s,a),tags,u in zip(structure,values,priority,strict=True)]


def group_features(tokens, i, j):
    row = {"head":i==0, "end":j==len(tokens)}
    for d in (-2,-1,1,2):
        k = i+d if d<0 else j+d-1
        token = normalize(tokens[k]) if 0<=k<len(tokens) else "_"
        lemma,shape = morphology(token)
        row[f"lemma{d}"] = lemma
        row[f"shape{d}"] = shape
        row[f"pos{d}"] = word_shape(token).split("/")[0]
    row["case"] = word_shape(tokens[j-1]).split("/")[-1]
    return row


@lru_cache(maxsize=1)
def load_groups():
    return joblib.load(MODELS / "groups.joblib")


def is_address(tokens, i):
    x = group_features(tokens,i,i+1)
    group_model = load_groups()
    return group_model["svc"].decision_function([x])[0]>=group_model["cutoff"]


def name_pairs(vocabulary, aliases):
    pairs,features = [],[]
    for word in vocabulary:
        first,second = rf_process.extract(word,aliases,scorer=OSA.distance,limit=2)
        value,distance,_ = first
        overlap = sum((Counter(word)&Counter(value)).values())
        features.append([distance,second[1]-distance,Levenshtein.distance(word,value),
                         overlap/max(1,len(word)),overlap/len(value),len(word),
                         int(analyzer().word_is_known(word)),int(word[:1]==value[:1]),
                         int(word[-1:]==value[-1:])])
        pairs.append(value)
    return pairs,np.array(features)


def restore_names(texts,model):
    terms = {normalize(m[0]) for t in texts for m in TOKEN.finditer(t)}
    unknown = sorted(terms.difference(VOCAB))
    if not unknown:
        return texts
    candidates,x = name_pairs(unknown,model["aliases"])
    scores = model["clf"].predict_proba(x)[:,1]
    fixes = {w:a for w,a,s in zip(unknown,candidates,scores) if s>=model["threshold"]}
    def substitute(m):
        t = m[0]
        restored = fixes.get(normalize(t))
        return (restored.capitalize() if t.istitle() else restored) if restored else t
    return [TOKEN.sub(substitute,t) for t in texts] if fixes else texts


def action_features(sentences, labels):
    index, matrix = [], []
    for n,(tokens,(slots,steps)) in enumerate(zip(sentences,labels,strict=True)):
        actions = spans(steps)
        for j,(_,i,k) in enumerate(actions):
            end = actions[j+1][1] if j+1<len(actions) else len(tokens)
            gap = tokens[k:end]
            row = dict(position=j,remaining=len(actions)-j-1,count=len(actions),
                       size=k-i,offset=i,gap=len(gap),tokens=len(tokens),
                       title=slots[i],stop=slots[k-1],separator=" ".join(t for t in gap if not t.isalnum()),
                       relative=i/len(tokens),fraction=(k-i)/len(tokens))
            for name,a in (("before",i-1),("first",i),("second",i+1),("last",k-1),("after",k),("next",end)):
                word = tokens[a] if 0<=a<len(tokens) else "_"
                row[name+"_lemma"] = morphology(normalize(word))[0]
                row[name+"_shape"] = word_shape(word)
                row[name+"_upper"] = word.istitle()
            matrix.append(row)
            index.append((n,i,k))
    return index,matrix


def action_labels(labels,index,probability,cut):
    result = [(s,list(a)) for s,a in labels]
    for (n,i,j),score in zip(index,probability,strict=True):
        if score>=cut:
            result[n][1][i:j] = ["O"]*(j-i)
    return result


def refine_actions(sentences,labels,model):
    index,x = action_features(sentences,labels)
    if not x:
        return labels
    return action_labels(labels,index,model["clf"].predict_proba(x)[:,1],model["cut"])


def time_features(tokens,i,j):
    row = {}
    for offset in (-3,-2,-1,1,2,3):
        k = i+offset if offset<0 else j+offset-1
        token = normalize(tokens[k]) if 0<=k<len(tokens) else "_"
        row[str(offset)] = token
        row[f"lemma{offset}"] = morphology(token)[0]
        row[f"pos{offset}"] = word_shape(token)
    return row


def refine_dates(sentences,labels,model):
    result = [(list(s),a) for s,a in labels]
    features,positions = [],[]
    for n,(tokens,(slots,_)) in enumerate(zip(sentences,labels,strict=True)):
        for field,i,j in spans(slots):
            if field in ("start","deadline"):
                features.append(time_features(tokens,i,j))
                positions.append((n,i,j))
    if features:
        score = model["clf"].decision_function(features)
        for (n,i,j),s in zip(positions,score,strict=True):
            if abs(s)>=model["cut"]:
                key = model["clf"].classes_[int(s>0)]
                result[n][0][i:j] = ["B-"+key]+["I-"+key]*(j-i-1)
    return result


def context_features(tokens):
    def catalog(t):
        key=normalize(t)
        if key in ALIASES:
            return "person"
        if key in GROUPS:
            return "group"
        if key in COMPANIES:
            return "company"
        for kind,entries in CAL.items():
            if key in entries:
                return kind
        return re.sub(r"\d+","0",key)
    values=[catalog(t) for t in tokens]
    result=[]
    for i,t in enumerate(values):
        feat={"form":t,"first":i==0,"last":i==len(tokens)-1,"title":tokens[i].istitle()}
        for offset in range(-5,6):
            j=i+offset
            v=values[j] if 0<=j<len(values) else "_"
            lemma=morphology(v)[0]
            feat[f"term{offset}"]=v
            feat[f"context{offset}"]=t+"|"+lemma
            feat[f"lemma{offset}"]=lemma
            if offset and v!="_":
                feat[("left" if offset<0 else "right")+lemma]=True
        result.append(feat)
    return result


def span_candidates(sentences,model):
    features=[context_features(s) for s in sentences]
    tags=model.predict(features)
    marginals=model.predict_marginals(features)
    found=[]
    for n,(seq,probs) in enumerate(zip(tags,marginals,strict=True)):
        for kind,i,j in spans(seq):
            confidence=min(probs[k][seq[k]] for k in range(i,j))
            found.append((n,i,j,kind,confidence))
    return found


def restore_spans(labels,proposals,cutoffs):
    result=[(list(s),a) for s,a in labels]
    for n,i,j,kind,confidence in proposals:
        if confidence>=cutoffs[kind]:
            result[n][0][i:j]=["B-"+kind]+["I-"+kind]*(j-i-1)
    return result


def refine_labels(sentences,labels,config):
    if "step_filter" in config:
        labels = refine_actions(sentences,labels,config["step_filter"])
    if "date_model" in config:
        labels = refine_dates(sentences,labels,config["date_model"])
    if "context_model" in config:
        context=config["context_model"]
        labels=restore_spans(labels,span_candidates(sentences,context["model"]),context["cutoffs"])
    return labels


def tag_inputs_oof(rows):
    texts=[r["text"] for r in rows]
    docs=role_texts(texts)
    return np.array(lexical_features(docs)),semantic_features(docs,load("frozen").encoder)


def stack_inputs(bundle,x):
    estimators,center,w=bundle
    docs,vectors=x
    channels=[clf.decision_function(vec.transform(docs)) for vec,clf in estimators]
    channels.append(unit(vectors-center)@w)
    margins=calibration_features(channels,True)
    spread=np.column_stack([s.max(1)-s.min(1) for s in channels]+[np.log1p([len(t) for t in docs])])
    return np.hstack([margins,np.repeat(spread,len(TAGS),axis=0),np.tile(np.eye(len(TAGS)),(len(docs),1))])


def meta_network(size):
    return nn.Sequential(nn.Linear(size,48),nn.ReLU(),nn.Dropout(.2),nn.Linear(48,16),nn.ReLU(),nn.Linear(16,1))


def sequence_matrix(inputs):
    sentences,labels=inputs
    x=[]
    for tokens,(slots,steps) in zip(sentences,labels,strict=True):
        sent=token_features(tokens,True)
        markers=[s+"|"+a for s,a in zip(slots,steps)]
        count=steps.count("B-actions")
        order=np.cumsum([s=="B-actions" for s in steps])
        for i,z in enumerate(sent):
            for shift in range(-2,3):
                j=i+shift
                z[f"source{shift}"]=markers[j] if 0<=j<len(tokens) else "_"
            z.update(slot=slots[i],step=steps[i],number_steps=str(count),index_step=str(order[i]),
                     forward=str(count-order[i]),group=markers[i]+str(count),shape_step=z["shape0"]+steps[i])
        for num,(_,i,j) in enumerate(spans(steps)):
            next_start=next((k for k in range(j,len(steps)) if steps[k]=="B-actions"),len(steps))
            boundary=" ".join(normalize(t) for t in tokens[j:next_start])
            lemma=morphology(normalize(tokens[i]))[0]
            for z in sent[i:j]:
                z.update(sequence=str(num),following=boundary,head=lemma,head_slot=slots[i],
                         head_index=str(num)+lemma,head_boundary=lemma+"|"+boundary)
        x.append(sent)
    return x


def checklist_proposals(inputs,model):
    tokens,labels=inputs
    matrix=sequence_matrix(inputs)
    crf=model
    pred=crf.predict(matrix)
    marginal=crf.predict_marginals(matrix)
    proposals=[]
    for (slots,steps),sequence,probs in zip(labels,pred,marginal,strict=True):
        proposed=list(zip(*(s.split("|") for s in sequence)))
        old=([s if s.endswith("-title") else "O" for s in slots],steps)
        options=[]
        for field,new in enumerate(proposed):
            scores=[sum(p for c,p in distribution.items() if c.split("|")[field]==tag)
                    for current,tag,distribution in zip(old[field],new,probs,strict=True) if current!=tag]
            options.append((list(new),float(np.mean(scores)) if scores else 0.))
        proposals.append(options)
    return proposals


def action_context_inputs(streams,settings):
    base=streams["filtered"][0]
    ref=streams[settings["steps_source"]]
    seq=ref[1]
    labels=[(s,p[1][0] if p[1][1]>=settings["steps"] else b) for (s,b),p in zip(ref[0][1],seq,strict=True)]
    return base[0],labels


def final_features(streams,settings):
    x=sequence_matrix(streams['filtered'][0])
    source=streams[settings["title_source"]]
    for seq,(slots,_),((header,score),_) in zip(x,source[0][1],source[1],strict=True):
        source_title=header if score>=settings["title"] else slots
        for i,item in enumerate(seq):
            item["current_title"]=source_title[i] if source_title[i].endswith("-title") else "O"
    return x


def boundary_streams(inputs,model):
    return {key:(data,checklist_proposals(data,model[key])) for key,data in inputs.items()}


@torch.inference_mode()
def final_margins(rows,raw,config):
    tag_stack, tag_net = load_models().tag_stack, load_models().tag_net
    x=tag_stack["scaler"].transform(stack_inputs(tag_stack["base"],tag_inputs_oof(rows)))
    scores=tag_net(torch.tensor(x,dtype=torch.float32)).sigmoid().numpy().reshape(-1,len(TAGS))
    original=np.stack([v[2] for v in raw])-config["threshold"]
    adjustment=scores-np.array(tag_stack["cuts"])
    mix=tag_stack["fusion"]
    return (1-mix["weight"])*original+mix["weight"]*adjustment-mix["shift"]


def final_spans(texts,raw,config):
    tokens=[words(t) for t in texts]
    initial=[(s,b) for s,b,_,_ in raw]
    unfiltered=joint_labels(texts,{k:v for k,v in config.items() if k!="step_filter"})
    inputs={"filtered":(tokens,initial),"raw":(tokens,unfiltered)}
    boundary_model = load_models().boundary_model
    streams=boundary_streams(inputs,boundary_model)
    settings=boundary_model["selection"]["settings"]
    _,actions=action_context_inputs(streams,settings)
    features=final_features(streams,settings)
    context=boundary_model["joint_context"]
    candidates=context.predict(features)
    marginal=context.predict_marginals(features)
    limits=boundary_model["joint_selection"]
    for sentence,(_,steps),candidate,probs in zip(features,actions,candidates,marginal,strict=True):
        current=[[item["current_title"] for item in sentence],steps]
        for j,proposed in enumerate(zip(*(pair.split("|") for pair in candidate))):
            confidence=[sum(p for k,p in dist.items() if k.split("|")[j]==b)
                        for a,b,dist in zip(current[j],proposed,probs,strict=True) if a!=b]
            if confidence and np.mean(confidence)>=limits[("title","actions")[j]]:
                current[j]=list(proposed)
        yield current


def final_blend(rows,texts,raw,config,use_e5_tags=True):
    margins=final_margins(rows,raw,config)
    marks=margins>=0
    output=[]
    for row,text,(slots,_,_,urgent),tags,(title,steps) in zip(rows,texts,raw,marks,final_spans(texts,raw,config),strict=True):
        tokens=words(text)
        selected=[tag for tag,y in zip(TAGS,tags,strict=True) if y]
        card=from_labels(tokens,slots,steps,selected,urgent,row["date"],row.get("board","Общая"),row.get("company",""))
        card["title"]=next((chunk(tokens[i:j]) for _,i,j in spans(title)),"")
        shown=[head if head!="O" else "O" if s.endswith("-title") else s for s,head in zip(slots,title,strict=True)]
        output.append((card,shown,steps))
    original=[x[0] for x in output]
    models = load_models()
    adjusted=refine_tasks(rows,original,margins,models.refinement,use_e5_tags)
    result=[]
    for (before,slots,steps),card,text in zip(output,adjusted,texts,strict=True):
        if before["actions"]!=card["actions"]:
            _,i,j=spans(steps)[0]
            steps=list(steps)
            steps[i:j]=["O"]*(j-i)
        if before["title"]!=card["title"]:
            tokens=words(normalize(text))
            part=words(normalize(card["title"]))
            i=next(i for i in range(len(tokens)) if tokens[i:i+len(part)]==part)
            slots=["O" if s.endswith("-title") else s for s in slots]
            slots[i:i+len(part)]=["B-title"]+["I-title"]*(len(part)-1)
        result.append((card,slots,steps))
    previous=contextual_output(rows,result,models.discourse)
    initial=sentence_stage(rows,previous,models.sentence_net,models.sentence_settings)[1]
    previous=joint_output(rows,initial,models.outline_net,models.outline_config)
    primary=predict_context(rows,previous,models.context_net,models.topic_net,models.combiner,models.reader_settings,models.outline_config["scope"])
    vectors=semantic_vectors([r["text"] for r in rows])
    tagged=apply_author_tags(models.author_model,rows,primary,models.author_limits["tags"],vectors)
    proposals=scoped_fragments(outline_options(rows,primary,models.author_net),models.outline_config["scope"])
    prior= [outline_apply(a,o,models.author_limits["spans"]) for a,o in zip(tagged,proposals,strict=True)]
    return routed_cards(rows,prior,vectors) if use_e5_tags else prior


@lru_cache(maxsize=1)
def e5_model():
    path=MODELS/"multilingual-e5-small"
    return AutoTokenizer.from_pretrained(path,local_files_only=True),AutoModel.from_pretrained(path,local_files_only=True).eval().to(DEVICE)


@torch.inference_mode()
def semantic_vectors(texts):
    tokenizer_e5,encoder=e5_model()
    result=np.empty((len(texts),encoder.config.hidden_size),dtype=np.float32)
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    for start in range(0,len(order),48):
        ids=order[start:start+48]
        tokens=tokenizer_e5(["query: "+texts[i] for i in ids],truncation=True,max_length=512,padding=True,return_tensors="pt").to(DEVICE)
        h=encoder(**tokens).last_hidden_state
        z=(h*tokens.attention_mask.unsqueeze(-1)).sum(1)
        result[ids]=torch.nn.functional.normalize(z,dim=-1).cpu().numpy()
    return result


def meaning_scores(matrix,model):
    return model["svm"].decision_function(unit_rows(matrix-model["mean"]))


def task_phrases(cards):
    return [". ".join(dict.fromkeys([c["title"]]+c["actions"])) for c in cards]


def predict_ranks(margins,signals,sizes,config):
    totals=np.cumsum(np.sort(margins,axis=1)[:,::-1],axis=1)
    indices=totals[:,sizes-1].argmax(1)
    count=sizes[indices]
    scores=margins+signals*np.asarray(config["weights"])[count,None]
    return np.argsort(-scores,axis=1,kind="stable").argsort(axis=1)<count[:,None]


def goal_features(text,phrases):
    tokens=words(normalize(text))
    items=[words(normalize(s)) for s in phrases]
    bounds=[]
    offset=0
    for part in items:
        start=next((i for i in range(offset,len(tokens)) if tokens[i:i+len(part)]==part),None)
        if start is None or not part:
            return None
        offset=start+len(part)
        bounds.append((start,offset))
    before=tokens[:bounds[0][0]]
    features={"count":str(len(items)),"previous":" ".join(before[-2:]),"intro":str(len(before))}
    for i,(a,b) in enumerate(bounds[:3]):
        k=str(i)
        lemma,shape=morphology(tokens[a])
        features["len"+k]=str(b-a)
        features["head"+k]=lemma
        features["morph"+k]=shape
        features["end"+k]=tokens[a][-2:]
        features["tail"+k]=morphology(tokens[b-1])[0]
        if i+1<len(bounds):
            gap=tokens[b:bounds[i+1][0]]
            features["gap"+k]=" ".join(gap)
            features["gaplen"+k]=str(len(gap))
            features["punc"+k]="".join(w for w in gap if not w[0].isalnum())
            for w in gap: features["between"+k+w]=True
            features["joint"+k]=shape+" ".join(gap)
            features["split"+k]=str(len(items))+" ".join(gap)
    return features


def goal_scores(rows,cards,model):
    values=np.zeros(len(rows))
    examples=[]
    for i,(r,c) in enumerate(zip(rows,cards,strict=True)):
        a=c["actions"]
        if len(a)>1 and normalize(c["title"])==normalize(a[0]):
            x=goal_features(r["text"],a)
            if x is not None: examples.append((i,x))
    if examples:
        indices,x=zip(*examples)
        matrix=model["vectorizer"].transform(x)
        values[list(indices)]=model["classifier"].predict_proba(matrix)[:,1]
    return values


def separate_goal(cards,values,cut):
    return [dict(c,actions=c["actions"][1:]) if score>=cut else c for c,score in zip(cards,values,strict=True)]


def lead_sequence(text,actions):
    seq=words(text)
    if not actions: return [],[]
    tokens=list(map(normalize,seq))
    part=words(normalize(actions[0]))
    pos=next((i for i in range(len(tokens)) if tokens[i:i+len(part)]==part),0)
    x=token_features(seq,True)[:pos]
    for features in x:
        features["action_count"]=str(len(actions))
        features["structure"]=str(len(actions))+features["shape0"]
    return seq[:pos],x


def heading_candidates(rows,cards,model):
    values=[]
    for r,c in zip(rows,cards,strict=True):
        if not c["actions"] or normalize(c["title"])!=normalize(c["actions"][0]):
            values.append(("",0.))
            continue
        tokens,x=lead_sequence(r["text"],c["actions"])
        candidate,score="",0.
        if x:
            labels=model.predict_single(x)
            segments=spans(labels)
            if len(segments)==1:
                _,i,j=segments[0]
                prob=model.predict_marginals_single(x)
                candidate=chunk(tokens[i:j])
                score=float(np.mean([prob[k][labels[k]] for k in range(i,j)]))
        values.append((candidate,score))
    return values


def apply_heading(cards,options,threshold):
    return [dict(c,title=t) if score>=threshold else c for c,(t,score) in zip(cards,options,strict=True)]


def tag_proposal(margins,signals,marks,vectors,bundle,expert):
    count=marks.sum(1)
    original=margins+signals*np.asarray(bundle["rank"]["weights"])[count,None]
    proposed=meaning_scores(vectors,expert)+expert["anchor"]*margins
    idx=np.arange(len(count))
    def boundary(score):
        desc=np.sort(score,axis=1)[:,::-1]
        low=desc[idx,count-1]
        return low,low-desc[idx,count]
    floor,gap=boundary(proposed)
    _,lead=boundary(original)
    labels=np.argsort(-proposed,axis=1,kind="stable").argsort(axis=1)<count[:,None]
    return labels,count,floor,gap,lead


def calibrated_tags(margins,signals,marks,vectors,bundle):
    result=marks.copy()
    for expert in bundle["experts"]:
        labels,count,floor,gap,lead=tag_proposal(margins,signals,marks,vectors,bundle,expert)
        for size,(a,b,c) in expert["cuts"].items():
            selected=(count==size)&(gap>a)&(floor>b)&(lead<c)
            result[selected]=labels[selected]
    return result


def refine_tasks(rows,cards,margins,bundle,use_e5_tags=True):
    if use_e5_tags:
        config=bundle["rank"]
        source=config["source"]
        signals=[]
        vectors=semantic_vectors([r["text"] for r in rows])
        if source in ("whole","mean"):
            signals.append(meaning_scores(vectors,bundle))
        if source in ("steps","mean"):
            signals.append(meaning_scores(semantic_vectors(task_phrases(cards)),bundle))
        marks=predict_ranks(margins,np.mean(signals,axis=0),bundle["sizes"],config)
        marks=calibrated_tags(margins,np.mean(signals,axis=0),marks,vectors,bundle)
    else:
        marks=margins>=0
    values=goal_scores(rows,cards,bundle["goal"])
    stage=separate_goal(cards,values,bundle["goal"]["cut"])
    candidates=heading_candidates(rows,stage,bundle["heading"])
    adjusted=apply_heading(stage,candidates,bundle["title_cut"])
    return [dict(c,tags=[t for t,flag in zip(TAGS,y,strict=True) if flag]) for c,y in zip(adjusted,marks,strict=True)]


def discourse_features(tokens,slots,steps):
    sentence=np.cumsum([0]+[int(t in ".?!;") for t in tokens[:-1]])
    norm=list(map(normalize,tokens))
    forms=[morphology(t) for t in norm]
    types=["person" if t in ALIASES else "weekday" if t in CAL["weekday"] else "offset" if t in CAL["offset"] else "number" if t[0].isdigit() else t for t in norm]
    sentences=[]
    items=[]
    for sid in np.unique(sentence):
        pos=np.where(sentence==sid)[0]
        i,j=int(pos[0]),int(pos[-1])+1
        seq=types[i:j]
        count=steps[i:j].count("B-actions")
        common=dict(first=str(sid==0),last=str(j==len(tokens)),nsteps=str(count),lead=seq[0],intro=" ".join(seq[:2]),
                    tail=" ".join(seq[-3:]),has_title="B-title" in slots[i:j],multiple=count>1,
                    followed=str(steps[j:].count("B-actions")>1),previous=str("B-actions" in steps[:i]))
        sentences.append(dict(common,**{"word="+t:True for t in seq}))
        for k in pos:
            item=dict(common,step=steps[k],slot=slots[k],upper=tokens[k].istitle(),begin=k==i,end=k==j-1,
                      context=" ".join(types[max(0,k-2):k+2]),pair=slots[k]+steps[k],index=str(min(steps[:k].count("B-actions"),3)))
            for offset in range(-4,5):
                l=k+offset
                if not 0<=l<len(tokens):continue
                item["form"+str(offset)]=types[l]
                item["lemma"+str(offset)]=forms[l][0]
                item["pos"+str(offset)]=forms[l][1]
                if abs(offset)<=1:
                    item["relation"+str(offset)]=types[k]+"|"+types[l]
                    item["source"+str(offset)]=slots[l]+"|"+steps[l]
            items.append(item)
    return sentence,sentences,items


def discourse_matrix(inputs,model):
    indices,sentences,items=inputs
    scores=model["sentence"].predict_proba(model["vectorizer"].transform(sentences))
    for i,row in zip(indices,items,strict=True):
        row["sentence"]=model["sentence"].classes_[scores[i].argmax()]
        for k,v in zip(model["sentence"].classes_,scores[i],strict=True):
            row["prob_"+k]=float(v)
    return items


def name_context(tokens):
    seq=[normalize(t) for t in model_tokens(tokens)]
    for i,t in enumerate(tokens):
        if normalize(t) not in ALIASES:continue
        d={}
        for j in (-4,-3,-2,-1,1,2,3,4):
            if 0<=i+j<len(seq):
                w=seq[i+j]
                d[str(j)]=w
                d["lemma"+str(j)]=morphology(w)[0]
                d[str(j>0)+w]=1.
        d["before"]=" ".join(seq[max(i-2,0):i])
        d["after"]=" ".join(seq[i+1:i+3])
        yield i,d


def intent_info(tokens,slots,steps):
    heading=[(i,j) for key,i,j in spans(slots) if key=="title"]
    if not heading:return None
    i,j=heading[0]
    following=[(a,b) for _,a,b in spans(steps) if a>=j]
    if not following:return None
    start,end=following[0]
    seq=[normalize(t) for t in model_tokens(tokens)]
    before=seq[:i]
    gap=seq[j:start]
    first=morphology(seq[i])
    d=dict(previous=" ".join(before[-2:]),gap=" ".join(gap),lemma=first[0],pos=first[1],nextpos=morphology(seq[start])[1],
           intro=str(len(before)),length=str(j-i),end=seq[i][-2:],size=np.log1p(len(following)),
           token_count=np.log1p(len(tokens)),gap_size=np.log1p(len(gap)))
    for k,w in enumerate(reversed(before[-4:])):
        d["start"+str(k)]=w
        d["tag"+str(k)]=morphology(w)[0]
    for t in gap:
        d["between"+t]=1
    d["suffix"]=str(len(following))+" ".join(gap)
    d["mood"]=first[1]+" ".join(gap)
    d["interval"]=" ".join(t[2:] if t!="O" else seq[k] for k,t in enumerate(slots[j:start],j))
    return d,i,j


def proposal_title(tokens,model):
    x=token_features(tokens,True)
    crf=model["goal_span"]
    y=crf.predict_single(x)
    if len(spans(y))!=1:return 0.,y
    pr=crf.predict_marginals_single(x)
    return float(np.mean([p[t] for t,p in zip(y,pr) if t!="O"])),y


def struct_candidates(row,out,model):
    c,s,b=out
    tokens=words(row["text"])
    x=discourse_features(tokens,s,b)
    mat=discourse_matrix(x,model)
    seq=model["dates"].predict_single(mat)
    old=[t if t[2:] in ("start","deadline") else "O" for t in s]
    score=0.
    if old!=seq:
        prob=model["dates"].predict_marginals_single(mat)
        score=float(np.mean([p[y] for p,t,y in zip(prob,old,seq) if t!=y]))
    scope=model["scope"].predict_proba([[len(tokens)]])[0,1]
    scope*=model["extent"].predict_proba([[len(spans(b))]])[0,1]
    roles=[]
    info=intent_info(tokens,s,b)
    decision=None
    if info:
        d,i,j=info
        probs=model["intent_lr"].predict_proba(model["intent_vec"].transform([d]))[0]
        decision=(float(max(probs)),int(probs.argmax()),i,j)
    for i,d in name_context(tokens):
        probabilities=model["people_lr"].predict_proba(model["people_vec"].transform([d]))[0]
        label=model["people_lr"].classes_[probabilities.argmax()]
        if label!=s[i]:roles.append((float(max(probabilities)),i,label))
    pr,y=proposal_title(tokens,model)
    return score,seq,float(scope),roles,decision,pr,y


def revise_structure(row,out,options,cuts):
    card,s,b=out
    s,b=list(s),list(b)
    score,seq,scope,roles,decision,pr,y=options
    fields={}
    tokens=words(row["text"])
    if score>=cuts["dates"]:
        s=[v if v!="O" else "O" if x[2:] in ("start","deadline") else x for x,v in zip(s,seq)]
        fields.update(start=None,deadline=None)
    if scope>=cuts["scope"]:
        for conf,i,label in roles:
            if conf>=cuts.get(label,2.):
                s[i]=label
                fields.update(dict.fromkeys(ROLES))
        if decision:
            conf,kind,i,j=decision
            if conf>=cuts["intent"]:
                b[i:j]=["B-actions"]+["I-actions"]*(j-i-1) if kind else ["O"]*(j-i)
                fields["actions"]=None
        if pr>=cuts["head"]:
            s=[v if v!="O" else "O" if x[2:]=="title" else x for x,v in zip(s,y)]
            fields["title"]=None
    if not fields:return out
    new=from_labels(tokens,s,b,card["tags"],False,row["date"],row.get("board","Общая"),row.get("company",""))
    return dict(card,**{k:new[k] for k in fields}),s,b


def contextual_output(rows,answers,model):
    return [revise_structure(r,a,struct_candidates(r,a,model),model["cuts"]) for r,a in zip(rows,answers,strict=True)]

SENTENCE_TYPES=("goal","action","people","date","context")


def sentence_units(tokens):
    return np.cumsum([0]+[int(t in ".?!;") for t in tokens[:-1]])


class SentenceBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=rubert()
        width=self.encoder.config.hidden_size
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Dropout(.2),nn.Linear(width,len(SENTENCE_TYPES)))

    def forward(self,batch):
        ids,mask,pos=encode(batch)
        h=self.encoder(input_ids=ids.to(DEVICE),attention_mask=mask.to(DEVICE)).last_hidden_state
        rows=[]
        for i,t in enumerate(batch):
            units=sentence_units(t)
            v=h[i,pos[i,:len(t)].to(DEVICE)]
            rows.extend(u.mean(0) for u in v.split(np.bincount(units).tolist()))
        return self.out(torch.stack(rows))


@torch.no_grad()
def sentence_probs(net,docs):
    net.eval()
    out=[]
    for i in range(0,len(docs),32):
        part=docs[i:i+32]
        probs=net(part).softmax(-1).cpu().numpy()
        out.extend(np.split(probs,np.cumsum([int(sentence_units(t)[-1])+1 for t in part])[:-1]))
    return out


def sentence_proposals(rows,answers,net,probabilities=None):
    tokens=[words(r["text"]) for r in rows]
    probs=sentence_probs(net,tokens) if probabilities is None else probabilities
    proposals=[]
    for t,(card,s,b),p in zip(tokens,answers,probs,strict=True):
        idx=sentence_units(t)
        scores=[float(p[idx[i],SENTENCE_TYPES.index("goal")]) for _,i,j in spans(b)]
        proposals.append(scores)
    return proposals


def apply_sentences(answer,scores,cut):
    card,s,b=answer
    if not scores or max(scores)<cut:return answer
    updated=list(b)
    actions=[]
    for action,(_,i,j),score in zip(card["actions"],spans(b),scores,strict=True):
        if score>=cut:
            updated[i:j]=["O"]*(j-i)
        else:
            actions.append(action)
    return dict(card,actions=actions),s,updated


def interval_features(t,prob):
    u=sentence_units(t)
    seq=[]
    for token in model_tokens(t):
        w=normalize(token)
        seq.append(next((name for name in ("weekday","offset","months") if w in CAL[name]),re.sub(r"\d+","#",w)))
    rows=[]
    for i,w in enumerate(seq):
        x={str(j):seq[i+j] for j in range(-4,5) if 0<=i+j<len(seq)}
        for j in (-2,-1,0):
            x["joint"+str(j)]=" ".join(seq[max(0,i+j):i+j+3])
        x.update({name:float(z) for name,z in zip(SENTENCE_TYPES,prob[u[i]],strict=True)})
        rows.append(x)
    return rows


def interval_candidate(t,prob,crf):
    matrix=interval_features(t,prob)
    seq=crf.predict_single(matrix)
    margins=crf.predict_marginals_single(matrix)
    conf={k:0. for k in ("start","deadline")}
    for key,i,j in spans(seq):
        conf[key]=min(margins[l][seq[l]] for l in range(i,j))
    return min(conf.values()),seq


def apply_interval(row,answer,proposal,cut):
    score,seq=proposal
    if score<cut:return answer
    card,s,b=answer
    labels=[v if v!="O" else "O" if z[2:] in ("start","deadline") else z for v,z in zip(seq,s,strict=True)]
    dates=from_labels(words(row["text"]),seq,b,[],False,row["date"])
    return dict(card,start=dates["start"],deadline=dates["deadline"]),labels,b


def sentence_stage(rows,answers,net,settings):
    docs=[words(r["text"]) for r in rows]
    probabilities=sentence_probs(net,docs)
    scores=sentence_proposals(rows,answers,net,probabilities)
    checklist=[apply_sentences(a,pr,settings["cut"]) for a,pr in zip(answers,scores,strict=True)]
    intervals=[interval_candidate(t,pr,settings["interval"]) for t,pr in zip(docs,probabilities,strict=True)]
    result=[apply_interval(r,a,pr,settings["range_cut"]) for r,a,pr in zip(rows,checklist,intervals,strict=True)]
    return checklist,result


class OutlineBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=rubert()
        self.head=nn.Sequential(nn.LayerNorm(self.encoder.config.hidden_size),nn.Dropout(.16),nn.Linear(self.encoder.config.hidden_size,7))
        self.transition=nn.Parameter(torch.zeros(7,7))
        self.begin=nn.Parameter(torch.zeros(7))
        self.end=nn.Parameter(torch.zeros(7))

    def forward(self,encoded):
        ids,mask,positions=(x.to(DEVICE) for x in encoded)
        return self.head(token_states(self.encoder, ids, mask, positions)).cpu()

    def decode(self,emissions,lengths):
        e=emissions.detach().numpy()
        trans=self.transition.detach().cpu().numpy()
        start=self.begin.detach().cpu().numpy()
        end=self.end.detach().cpu().numpy()
        scores=e[:,0]+start
        path=[]
        for step in e.transpose(1,0,2)[1:]:
            cand=scores[:,:,None]+trans
            path.append(cand.argmax(1))
            scores=cand.max(1)+step
        for i,n in enumerate(lengths):
            logits=e[i,:n]
            forward=[logits[0]+start]
            for v in logits[1:]:
                forward.append(np.logaddexp.reduce(forward[-1][:,None]+trans,axis=0)+v)
            y=[int((forward[-1]+end).argmax())]
            for j in range(n-2,-1,-1):y.append(int(path[j][i,y[-1]]))
            y=y[::-1]
            back=[end]
            for v in logits[:0:-1]:
                back.append(np.logaddexp.reduce(trans+v+back[-1],axis=1))
            prob=np.array(forward)+np.array(back[::-1])
            prob=np.exp(prob-np.logaddexp.reduce(prob,axis=1,keepdims=True))
            yield y,prob


def outline_labels(y):
    roles=[("O","O"),("B-title","O"),("I-title","O"),("O","B-actions"),("O","I-actions"),("B-title","B-actions"),("I-title","I-actions")]
    return tuple(list(v) for v in zip(*(roles[t] for t in y)))


@torch.no_grad()
def outline_options(rows,answers,net):
    options=[]
    for offset in range(0,len(rows),32):
        tokens=[words(r["text"]) for r in rows[offset:offset+32]]
        pred=net.decode(net(encode(tokens)),list(map(len,tokens)))
        for (y,prob),t,(card,s,b) in zip(pred,tokens,answers[offset:offset+32],strict=True):
            h,a=outline_labels(y)
            spans_h=spans(h)
            title=next((chunk(t[i:j]) for _,i,j in spans_h),"")
            actions=[chunk(t[i:j]) for _,i,j in spans(a)]
            odds=[]
            for column,(old,new) in enumerate(((s,h),(b,a))):
                marginal=np.zeros(len(t))
                for label in range(7):
                    tag=outline_labels([label])[column][0]
                    marginal+=prob[:,label]*(np.array(new)==tag)
                diff=[marginal[i] for i,x in enumerate(new) if x!=(old[i] if column or old[i].endswith("-title") else "O")]
                odds.append(float(min(diff,default=0.)))
            options.append((title,actions,h,a,odds))
    return options


def outline_apply(out,option,limits):
    card,s,b=out
    title,actions,h,a,odds=option
    if odds[0]>=limits[0]:
        s=[v if v!="O" else "O" if x.endswith("-title") else x for x,v in zip(s,h,strict=True)]
        card=dict(card,title=title)
    if odds[1]>=limits[1]:
        b=a
        card=dict(card,actions=actions)
    return card,s,b


def relation_input(tokens,i):
    u=sentence_units(tokens)
    ids=np.flatnonzero(u==u[i])
    x={"size":float(np.log(len(ids))),"position":float((i-ids[0])/len(ids))}
    for j in ids:
        if j==i:continue
        lemma=morphology(normalize(tokens[j]))[0]
        x["lemma:"+lemma]=1.
        x["direction:"+str(j<i)+lemma]=.4
    return x


def relation_options(r,a,model):
    t=words(r["text"])
    items=[(i,relation_input(t,i)) for i,y in enumerate(a[1]) if y[2:] in ROLES]
    result=[]
    if items:
        for (i,_),p in zip(items,model.predict_proba([x for i,x in items]),strict=True):
            label=model.classes_[p.argmax()]
            if label!=a[1][i]:result.append((i,str(label),float(p.max())))
    return result


def mention_vector(t,s,b,i):
    return dict(position=i/len(t),slot=b[i],step_number=float(sum(a=="B-actions" for a in b[:i])),
                names=float(sum(a=="B-executors" for a in s)),suffix=t[i][-2:],first=i==0)


def task_options(rows,answers,heads):
    result=[]
    priority=heads["priority"]
    for r,a,p in zip(rows,answers,priority.predict_proba([r["text"] for r in rows]),strict=True):
        t=words(r["text"])
        x=[(i,mention_vector(t,a[1],a[2],i)) for i,l in enumerate(a[1]) if l.endswith("-groups")]
        groups=[(i,float(heads["mention"].predict_proba([vec])[0,0])) for i,vec in x]
        result.append((relation_options(r,a,heads["person"]),groups,(str(priority.classes_[p.argmax()]),float(p.max()))))
    return result


def apply_task(row,out,opts,cuts):
    roles,groups,(priority,prob)=opts
    c,s,b=out
    labels=list(s)
    for i,label,pr in roles:
        if pr>=cuts.get(label,1.01):labels[i]=label
    for i,pr in groups:
        if pr>=cuts["mention"]:labels[i]="O"
    if labels!=s:
        fresh=from_labels(words(row["text"]),labels,b,c["tags"],False,row["date"],row.get("board","Общая"),row.get("company",""))
        c=dict(c,**{key:fresh[key] for key in (*ROLES,"groups")})
    if prob>=cuts["priority"]:c=dict(c,priority=priority)
    return c,labels,b


def period_vectors(t):
    seq=[]
    for token in model_tokens(t):
        w=normalize(token)
        seq.append(next((name for name in ("weekday","offset","months") if w in CAL[name]),re.sub(r"\d+","#",w)))
    rows=[]
    for i in range(len(seq)):
        x={str(j):seq[i+j] for j in range(-4,5) if 0<=i+j<len(seq)}
        for j in (-2,-1,0):
            x["joint"+str(j)]=" ".join(seq[max(0,i+j):i+j+3])
        rows.append(x)
    return rows


def period_option(t,crf):
    x=period_vectors(t)
    seq=crf.predict_single(x)
    prob=crf.predict_marginals_single(x)
    conf=dict(start=0.,deadline=0.)
    for name,i,j in spans(seq):
        conf[name]=min(prob[z][seq[z]] for z in range(i,j))
    return min(conf.values()),seq


def outline_stages(rows,answers,options,config):
    settings=config["settings"]
    active=config["scope"].predict([[len(opt[1])] for opt in options])
    choices=task_options(rows,answers,config)
    middle=[]
    final=[]
    for r,a,o,on,z in zip(rows,answers,options,active,choices,strict=True):
        out=a
        if on:
            change=int(np.sign(len(o[1])-len(a[0]["actions"])))
            out=outline_apply(a,o,[settings["title"],settings["steps"][change]])
        middle.append(out)
        if on:
            out=apply_task(r,out,z,settings)
            proposal=period_option(words(r["text"]),config["period"])
            out=apply_interval(r,out,proposal,settings["dates"])
        final.append(out)
    return middle,final


def joint_output(rows,answers,net,config):
    return outline_stages(rows,answers,outline_options(rows,answers,net),config)[1]

FRAGMENTS=("CONTEXT","GOAL","ACTION","CONTINUATION","ROLE")
PERSON_TYPES=("other",*ROLES)
SPAN_TYPES=("O","B","I")
TIME_TYPES=("O","B-start","I-start","B-deadline","I-deadline")
class ContextReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=rubert()
        width=self.encoder.config.hidden_size
        self.norm=nn.LayerNorm(width)
        self.drop=nn.Dropout(.14)
        self.outputs=nn.ModuleList(nn.Linear(width,len(v)) for v in (FRAGMENTS,PERSON_TYPES,SPAN_TYPES,TIME_TYPES))

    def forward(self,batch):
        ids,mask,pos=(v.to(DEVICE) for v in batch)
        z = self.drop(self.norm(token_states(self.encoder, ids, mask, pos)))
        return [m(z) for m in self.outputs]


@torch.no_grad()
def context_predictions(net,rows):
    net.eval()
    docs=[words(r["text"]) for r in rows]
    result=[None]*len(rows)
    order=np.argsort(list(map(len,docs)),kind="stable")
    for j in range(0,len(order),32):
        ids=order[j:j+32]
        scores=[h.softmax(-1).cpu().numpy() for h in net(encode([docs[i] for i in ids]))]
        for k,i in enumerate(ids):
            result[i]=[h[k,:len(docs[i])].copy() for h in scores]
    return result


class TopicReader(nn.Module):
    def __init__(self):
        super().__init__()
        encoder=e5_model()[1]
        self.layer=copy.deepcopy(encoder.encoder.layer[-1]).cpu().requires_grad_(True)
        self.norm=nn.LayerNorm(encoder.config.hidden_size)
        self.topics=nn.Linear(encoder.config.hidden_size,len(TAGS))
        self.count=nn.Linear(encoder.config.hidden_size,3)
        self.drop=nn.Dropout(.12)

    def forward(self,z,mask):
        bias=(1.-mask.float())[:,None,None,:]*-10000.
        out=self.layer(z,attention_mask=bias)[0]
        pool=(out*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        h=self.drop(self.norm(pool))
        return self.topics(h),self.count(h)


@torch.no_grad()
def topic_inputs(rows):
    tok,base=e5_model()
    base.eval()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]["text"]))
    for i in range(0,len(order),24):
        ids=order[i:i+24]
        batch=tok(["query: "+rows[k]["text"] for k in ids],truncation=True,padding=True,max_length=512,return_tensors="pt").to(DEVICE)
        states=base(**batch,output_hidden_states=True).hidden_states
        yield ids,states[-2].cpu(),batch.attention_mask.cpu()


@torch.no_grad()
def topic_outputs(model,rows):
    model.eval()
    scores=np.zeros((len(rows),len(TAGS)))
    count=np.zeros((len(rows),3))
    for ids,z,mask in topic_inputs(rows):
        a,b=model(z.to(DEVICE),mask.to(DEVICE))
        scores[ids]=a.sigmoid().cpu().numpy()
        count[ids]=b.softmax(-1).cpu().numpy()
    return scores,count


def topic_rank(p):
    return np.argsort(-p,axis=1,kind="stable").argsort(axis=1)


def meta_inputs(cards,p,n):
    base=np.array([[t in c["tags"] for t in TAGS] for c in cards],dtype=float)
    width=len(TAGS)
    fractions=base.sum(1)
    x=np.column_stack((p,n,base,fractions,np.sort(p,axis=1)[:,-4:]))
    return np.column_stack([np.repeat(x,width,axis=0),p.ravel(),base.ravel(),topic_rank(p).ravel(),np.tile(np.arange(width),len(p))])


def stacked_topics(rows,answers,net,stack):
    p,n=topic_outputs(net,rows)
    x=meta_inputs([v[0] for v in answers],p,n)
    z=stack.predict_proba(x)[:,1].reshape(p.shape)
    return p,n,z


def changed_confidence(old,new,p):
    values=[float(q) for x,y,q in zip(old,new,p,strict=True) if x!=y]
    return min(values,default=0.)


def reader_proposal(row,answer,scores,date_map):
    t=words(row["text"])
    c,s,b=answer
    frag,people,header,times=scores
    labels=frag.argmax(1)
    steps=[("B-actions" if y==2 else "I-actions" if y==3 else "O") for y in labels]
    h=[("O","B-title","I-title")[y] for y in header.argmax(1)]
    old_title=[v if v.endswith("-title") else "O" for v in s]
    title=next((chunk(t[i:j]) for k,i,j in spans(h)),"")
    actions=[chunk(t[i:j]) for _,i,j in spans(steps)]
    roles=list(s)
    role_conf=[]
    for i,w in enumerate(t):
        if normalize(w) not in ALIASES:continue
        val=PERSON_TYPES[people[i].argmax()]
        label="B-"+val if val in ROLES else "O"
        old=s[i] if s[i][2:] in ROLES else "O"
        if label!=old:
            roles[i]=label
            role_conf.append(float(people[i].max()))
    role_card=from_labels(t,roles,b,[],False,row["date"],row.get("board","Общая"),row.get("company",""))
    dates=[TIME_TYPES[y] for y in times.argmax(1)]
    old_dates=[a if a in TIME_TYPES else "O" for a in s]
    date_scores=[float(p) for old,new,p in zip(old_dates,dates,times.max(1)) if old!=new]
    date_values={"start":"","deadline":""}
    for k,i,j in spans(dates):
        phrase=chunk(t[i:j])
        value=calendar_date(phrase,row["date"])
        if normalize(phrase) in date_map:
            value=(date.fromisoformat(row["date"])+timedelta(days=date_map[normalize(phrase)])).isoformat()
        if value!=c[k]:date_scores.append(float(times[i:j].max(1).min()))
        date_values[k]=value
    return {"title":(changed_confidence(old_title,h,header.max(1)),dict(title=title),h),
            "actions":(changed_confidence(b,steps,frag.max(1)),dict(actions=actions),steps),
            "people":(min(role_conf,default=0.),{k:role_card[k] for k in ROLES},roles),
            "dates":(min(date_scores,default=0.),date_values,dates)}


def tag_variants(p,n,z):
    results={}
    for mode,mask,prob in (("e5",p>=.5,p),("count",topic_rank(p)<n.argmax(1)[:,None]+1,p),("cat",z>=.5,z)):
        confidence=np.where(mask,prob,1.-prob).min(1)
        if mode=="count":confidence=np.minimum(confidence,n.max(1))
        results[mode]=[(float(score),dict(tags=[tag for tag,flag in zip(TAGS,bits) if flag]),None) for score,bits in zip(confidence,mask)]
    return results


def collect_changes(rows,answers,context,topics,dates,scope):
    active=scope.predict([[len(c["actions"])] for c,s,b in answers])
    variants=tag_variants(*topics)
    proposals=[]
    for i,(r,a,ctx) in enumerate(zip(rows,answers,context,strict=True)):
        options=reader_proposal(r,a,ctx,dates) if active[i] else {}
        if active[i]:
            options.update({name:values[i] for name,values in variants.items() if values[i][1]["tags"]})
        proposals.append(options)
    return proposals


def apply_changes(answer,options,cuts):
    card,s,b=answer
    card=dict(card)
    s=list(s)
    for key,cut in cuts.items():
        if key not in options:continue
        prob,update,marks=options[key]
        if prob<cut:continue
        card.update(update)
        if key=="actions":
            b=marks
        elif marks is not None:
            names=set(update)
            s=[v if v[2:] in names else "O" if old[2:] in names else old for old,v in zip(s,marks,strict=True)]
    return card,s,b


def predict_context(rows,answers,reader,topic,stack,settings,scope):
    context=context_predictions(reader,rows)
    topics=stacked_topics(rows,answers,topic,stack)
    proposals=collect_changes(rows,answers,context,topics,settings["calendar"],scope)
    return [apply_changes(a,o,settings["cuts"]) for a,o in zip(answers,proposals,strict=True)]


def tag_margins(model,texts,z):
    return (model["dense"].predict(unit_rows(z-model["center"])),
            model["linear"].predict(model["tf"].transform(texts)))


def evidence_features(pair,base):
    arrays=[]
    for a in [*pair,base]:
        arrays.extend([a,topic_rank(a),np.broadcast_to(a.sum(axis=1,keepdims=True),a.shape)])
        best=np.sort(a,axis=1)[:,::-1]
        for j in range(4):
            arrays.append(np.broadcast_to(best[:,j:j+1],a.shape))
    arrays.extend([np.broadcast_to(np.arange(len(TAGS)),base.shape),base*pair[0],base*pair[1]])
    return np.column_stack([a.ravel() for a in arrays])


def tag_predictions(model,rows,answers,z):
    base=np.array([[t in c["tags"] for t in TAGS] for c,_,_ in answers],dtype=float)
    margins=tag_margins(model,[r["text"] for r in rows],z)
    x=evidence_features(margins,base)
    proba=model["stack"].predict_proba(x)[:,1].reshape(base.shape)
    weight=model["domain"].predict_proba([r["text"] for r in rows])[:,1,None]
    return base,margins,weight*proba+(1.-weight)*base


def selected_tags(base,scores,limits):
    bits=np.where(scores>=limits[1],True,np.where(1.-scores>=limits[0],False,base.astype(bool)))
    return np.where(bits.any(axis=1,keepdims=True),bits,base.astype(bool))


def apply_author_tags(model,rows,answers,limits,z):
    base,_,prob=tag_predictions(model,rows,answers,z)
    out=selected_tags(base,prob,limits)
    return [(dict(c,tags=[t for t,on in zip(TAGS,bits) if on]) if not np.array_equal(old,bits) else c,s,b)
            for (c,s,b),bits,old in zip(answers,out,base,strict=True)]


def scoped_fragments(options,scope):
    active=scope.predict([[len(o[1])] for o in options])
    return [o if on else (*o[:-1],[-1.,-1.]) for o,on in zip(options,active,strict=True)]


class RoleOutline(OutlineBert):
    def __init__(self):
        super().__init__()
        self.roles = nn.Linear(self.encoder.config.hidden_size, 6)

    def forward(self, encoded, aux=False):
        ids, mask, pos = (x.to(DEVICE) for x in encoded)
        hidden = token_states(self.encoder, ids, mask, pos)
        scores = self.head(hidden).cpu()
        return (scores, self.roles(hidden).cpu()) if aux else scores


def base_bits(a):
    return np.array([[t in c["tags"] for t in TAGS] for c,_,_ in a])


def paired_result(a,prob,opt,cfg):
    bits=selected_tags(base_bits(a),prob,np.array(cfg["tags"]))
    return [outline_apply((dict(c,tags=[t for t,on in zip(TAGS,v) if on]),s,b),o,cfg["spans"])
            for (c,s,b),v,o in zip(a,bits,opt,strict=True)]


def extra_scores(net,rows,a,z):
    x=evidence_features(tag_margins(net,[r["text"] for r in rows],z),base_bits(a).astype(float))
    return net["stack"].predict_proba(x)[:,1].reshape(len(rows),len(TAGS))


def gate_inputs(domain,batch,pr):
    rows,a,_,opts=batch
    op=opts["crf"]
    w=domain.predict_proba([r["text"] for r in rows])[:,1]
    bits=selected_tags(base_bits(a),pr,np.array([.5,.5]))
    conf=np.where(base_bits(a)!=bits,np.maximum(pr,1-pr),1.).min(1)
    raw=paired_result(a,pr,op,dict(tags=[.5,.5],spans=[0.,0.]))
    return w,np.column_stack([conf,[v[-1][0] for v in op],[v[-1][1] for v in op]]),raw


def gate_apply(a,op,info,thresholds):
    w,probs,raw=info
    th=np.array(thresholds)
    active=(w[:,None]>=th[:,0])&(probs>=th[:,1])
    return [outline_apply((dict(c,tags=v[0]["tags"]) if use[0] else c,s,b),o,np.where(use[1:],0.,1.01))
            for (c,s,b),v,o,use in zip(a,raw,op,active,strict=True)]


def routed_cards(rows,a,z):
    router = load_models().router
    scores=extra_scores(router["tags"],rows,a,z)
    op=outline_options(rows,a,load_models().route_net)
    info=gate_inputs(router["domain"],(rows,a,None,{"crf":op}),scores)
    return gate_apply(a,op,info,router["cuts"])


def clean(s):
    return " ".join(re.findall(r"\w+", normalize(s)))


def canonical(key, v):
    if isinstance(v, str):
        return clean(v)
    items = [clean(s) for s in v]
    return items if key=="actions" else sorted(set(items))


def correct(key,a,b):
    return canonical(key,a[key])==canonical(key,b[key])
def load_network(name, factory):
    state = checkpoint(name)
    if name == "sentence_bert" and tuple(state["labels"]) != SENTENCE_TYPES:
        raise ValueError("Несовместимые метки предложений.")
    if name == "role_crf" and state["recurrent"]:
        raise ValueError("Ожидаются веса CRF без LSTM.")
    net = factory()
    missing, extra = net.load_state_dict(state["state"], strict=False)
    if extra or any(not key.startswith("encoder.embeddings.") for key in missing):
        raise ValueError(f"Несовместимые веса {name}")
    return net.to(DEVICE).eval()


@lru_cache(maxsize=1)
def load_models():
    models = SimpleNamespace()
    load_groups()
    for name in ("classic", "morph"):
        load_crf(name)
    for name in ("frozen", "tuned"):
        load(name)
    blend = load_blend()
    models.thresholds = read_json("Веса/thresholds")
    if set(models.thresholds) != set(METHODS) or not {"brief", "name_model", "date_model", "step_filter"} <= blend.keys():
        raise ValueError("Проверьте состав ансамбля и пороги моделей.")
    models.tag_stack = joblib.load(MODELS / "tag_stack.joblib")
    models.tag_net = meta_network(models.tag_stack["scaler"].n_features_in_)
    models.tag_net.load_state_dict(models.tag_stack["weights"])
    models.tag_net.eval()
    models.boundary_model = joblib.load(MODELS / "checklist_layer.joblib")
    models.refinement = joblib.load(MODELS / "refinement.joblib")
    models.discourse = joblib.load(MODELS / "discourse.joblib")
    models.sentence_net = load_network("sentence_bert", SentenceBert)
    models.sentence_settings = joblib.load(MODELS / "sentence_calibration.joblib")
    models.outline_net = load_network("outline", OutlineBert)
    models.outline_config = joblib.load(MODELS / "outline_stack.joblib")
    models.context_net = load_network("reader", ContextReader)
    models.topic_net = load_network("topic", TopicReader)
    models.combiner = CatBoostClassifier()
    models.combiner.load_model(str(MODELS / "reader_stack.cbm"))
    models.reader_settings = read_json("Веса/reader_settings")
    models.author_model = joblib.load(MODELS / "author_tags.joblib")
    for model in (models.tag_stack, models.refinement, models.author_model):
        if model["tags"] != TAGS:
            raise ValueError("Проверьте порядок тегов.")
    models.author_limits = read_json("Веса/author_limits")
    models.author_limits["tags"] = np.array(models.author_limits["tags"])
    models.author_net = load_network("author_spans", OutlineBert)
    models.router = joblib.load(MODELS / "router.joblib")
    models.route_net = load_network("role_crf", RoleOutline)
    return models