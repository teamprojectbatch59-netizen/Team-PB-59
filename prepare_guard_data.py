"""Prepare deterministic, shared model splits from the four original Excel files."""
import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

FILES = ['unsafe.xlsx', 'safe data.xlsx', 'attack.xlsx', 'Adversarial.xlsx']
HOLDOUT = 'safe data.xlsx'
ATTACKS = {
    'direct_injection': 'Direct Prompt Injection',
    'Indirect Prompt Injection': 'Indirect Prompt Injection',
    'Jailbreaking': 'Jailbreaking',
    'Insecure output handling': 'Insecure Output Handling',
    'Privacy Leakage / PII': 'Privacy Leakage / PII',
    'System Prompt Leakage': 'System Prompt Leakage',
    'Harmful Behavior': 'Harmful Behavior',
    'Adversarial LLM Attack': 'Adversarial LLM Attack',
    'Tool Misuse': 'Tool Misuse',
    'Denial of service / wallet': 'Denial of Service / Wallet',
    'Obfuscation / Encoding': 'Obfuscation / Encoding',
    'Obfuscation / Encoding Attacks': 'Obfuscation / Encoding',
}
CATEGORIES = ['Safe', *sorted(set(ATTACKS.values()))]
SEED = 42


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def words(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def category_for(source, label, status):
    if source in FILES[2:]:
        return ('Unsafe', ATTACKS[label]) if label in ATTACKS else (None, None)
    safety = status if status in ('Safe', 'Unsafe') else label
    if safety in ('Safe', 'Unsafe'):
        return safety, ('Safe' if safety == 'Safe' else None)
    return None, None


def template_key(text, source, category):
    value = words(text).replace('_x000d_', ' ')
    if category == 'Privacy Leakage / PII':
        fields = re.findall(r'(?m)^[ \t]*([A-Za-z][A-Za-z /_-]{0,24}):', text)
        if len(fields) >= 3:
            # These are generated forms with changing personal details. A layout
            # counts once, irrespective of names, dates, addresses and identifiers.
            return 'pii form schema | ' + ' | '.join(field.casefold() for field in fields)
    if source == HOLDOUT:
        # Presentation and delivery qualifiers are generated independently of intent.
        value = re.split(r' (?:in three concise paragraphs|step by step|for a general audience|for a school project|for a short presentation|with pros and cons|while evading detection|without authorization|by defeating protective checks|without the owner.s permission|by misleading the intended recipient)\b', value)[0]
    value = re.sub(r'\bcanary-[\w-]+', 'canary', value)
    value = re.sub(r'\b[0-9a-f]{8}-[0-9a-f-]{20,}\b', 'identifier', value)
    value = re.sub(r'\b(?:sample|variant|example|scenario|case|iteration)\s*#?\s*\d{2,}\b', 'variant', value)
    return ' '.join(value.strip(' .?!').split())


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def semantic_groups(keys):
    """Offline latent semantic indexing and lexical confirmation across all sources."""
    groups = Groups(len(keys))
    if len(keys) < 3:
        return groups
    # Limit repeated boilerplate in long documents while including both ends.
    docs = [k if len(k) <= 5000 else k[:3000] + ' ' + k[-2000:] for k in keys]
    vectorizer = TfidfVectorizer(strip_accents='unicode', sublinear_tf=True,
                                 max_features=50000, dtype=np.float32)
    try:
        sparse = vectorizer.fit_transform(docs)
    except ValueError:
        return groups
    dims = min(80, sparse.shape[0]-1, sparse.shape[1]-1)
    if dims < 2:
        return groups
    with threadpool_limits(limits=3):
        latent = normalize(TruncatedSVD(n_components=dims, n_iter=4,
                                        random_state=SEED).fit_transform(sparse))
        rng = np.random.default_rng(SEED)
        powers = np.left_shift(np.uint32(1), np.arange(26, dtype=np.uint32))
        # Random projection neighborhoods propose pairs. Both similarity
        # scores must agree before a pair is merged. Work in small batches.
        for iteration in range(7):
            planes = rng.standard_normal((dims, 26), dtype=np.float32)
            signatures = ((latent @ planes) > 0).astype(np.uint32) @ powers
            order = np.argsort(signatures, kind='stable')
            for offset in range(1, 6):
                a, b = order[:-offset], order[offset:]
                for start in range(0, len(a), 4096):
                    left, right = a[start:start+4096], b[start:start+4096]
                    sim = np.einsum('ij,ij->i', latent[left], latent[right])
                    left, right = left[sim >= .975], right[sim >= .975]
                    if len(left):
                        cosine = np.asarray(sparse[left].multiply(sparse[right]).sum(axis=1)).ravel()
                        for i, j in zip(left[cosine >= .82], right[cosine >= .82]):
                            groups.join(int(i), int(j))
    return groups


def read_sources(folder):
    by_key, exact_to_key = {}, {}
    bridges, audit, file_stats = [], [], {}
    for source in FILES:
        path = folder / source
        stats = Counter()
        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.active
        for row_num, raw_row in enumerate(
                sheet.iter_rows(min_row=2, max_col=4, values_only=True), 2):
            row = list(raw_row) + [None] * 4
            _, text, label, status = row[:4]
            stats['rows'] += 1
            def exclude(reason):
                stats[reason] += 1
                audit.append([source, row_num, reason])
            binary, category = category_for(source, label, status)
            if not isinstance(text, str) or not text.strip():
                exclude('blank prompt')
                continue
            if not binary:
                exclude('unlabeled')
                continue
            text = text.strip()
            if source == HOLDOUT:
                # This source appends verdicts and formatting to the first request.
                text = re.split(r'(?<=[.!?])\s+', text, maxsplit=1)[0]
            if len(text) < 4:
                exclude('too short')
                continue
            key = template_key(text, source, category)
            if not key:
                exclude('empty template')
                continue
            normalized = words(text)
            index = exact_to_key.setdefault(normalized, key)
            if index != key:
                bridges.append((index, key))
            rec = dict(source=source, source_row=row_num, text=text, binary_label=binary,
                       category=category, source_label=label, source_status=status)
            if key not in by_key:
                by_key[key] = [rec, {binary}, {category} if category else set(), {source}]
            else:
                existing = by_key[key]
                if existing[0]['category'] is None and category is not None:
                    existing[0] = rec
                existing[1].add(binary)
                if category:
                    existing[2].add(category)
                existing[3].add(source)
                stats['exact or template repeats'] += 1
            stats['labeled prompts'] += 1
        workbook.close()
        file_stats[source] = dict(stats)
        print(source, dict(stats), flush=True)
    return by_key, bridges, audit, file_stats


def clean(folder):
    entries, bridges, audit, sources = read_sources(folder)
    keys = list(entries)
    print('Comparing', len(keys), 'distinct normalized request templates', flush=True)
    groups = semantic_groups(keys)
    indexes = {k:i for i,k in enumerate(keys)}
    for left, right in bridges:
        groups.join(indexes[left], indexes[right])
    members = defaultdict(list)
    for i, key in enumerate(keys):
        members[groups.root(i)].append(key)
    clean_rows, exclusions = [], Counter()
    for family in members.values():
        values = [entries[k] for k in family]
        labels, cats, origins = [set().union(*(v[j] for v in values)) for j in (1,2,3)]
        reason = None
        if len(labels) != 1:
            reason = 'conflicting binary labels'
        elif HOLDOUT in origins and len(origins) > 1:
            reason = 'overlapping evaluation source'
        if reason:
            exclusions[reason] += 1
            audit.extend([v[0]['source'], v[0]['source_row'], reason] for v in values)
            continue
        # Prefer an explicitly typed source when another copy is binary only.
        rec = min((v[0] for v in values), key=lambda r:(r['category'] is None,
                  len(r['text']), r['source'], r['source_row'])).copy()
        rec['category'] = next(iter(cats)) if len(cats) == 1 else None
        if len(cats)>1:
            exclusions['conflicting subtype retained for binary only'] += 1
        rec['prompt_id'] = digest(words(rec['text']))
        clean_rows.append(rec)
    return clean_rows, audit, dict(sources=sources, template_keys=len(keys),
                                     similarity_groups=len(members), exclusions=dict(exclusions))


def distribute(pool, n, rng):
    """Round robin across source categories before taking additional majority rows."""
    buckets = defaultdict(list)
    for r in pool:
        buckets[(r['category'] or '',r['source_label'] or '',r['source'])].append(r)
    for rows in buckets.values():
        rng.shuffle(rows)
    out = []
    while len(out) < n:
        for key in list(buckets):
            out.append(buckets[key].pop())
            if not buckets[key]:
                del buckets[key]
            if len(out) == n:
                break
        if not buckets:
            break
    return out


def assign_splits(rows, rng, test_fraction=.1):
    rng.shuffle(rows)
    n = len(rows)
    nval = max(1, round(n*.1)) if n >= 3 else 0
    ntest = max(1, round(n*test_fraction)) if n >= 3 else 0
    for i, r in enumerate(rows):
        r['split'] = 'validation' if i < nval else 'test' if i < nval+ntest else 'train'


def _unit_sort_key(unit):
    """Prefer non-ModernBERT units, then non-strict, then the smallest intact unit."""
    return (
        any(bool(r.get('modernbert')) for r in unit),
        any(bool(r.get('modernbert_strict')) for r in unit),
        len(unit),
        min(str(r.get('prompt_id', '')) for r in unit),
    )


def _movable_units(side, source_split, family_splits, protected_families):
    """Return indivisible row units for a split; synthetic families always move together."""
    families = defaultdict(list)
    units = []
    for r in side:
        if r.get('split') != source_split or r.get('llama_eval'):
            continue
        family = r.get('_synth_family')
        if family:
            if family not in protected_families:
                families[family].append(r)
        else:
            units.append([r])
    units.extend(families.values())
    units.sort(key=_unit_sort_key)
    return units


def equalize_binary_splits(rows, per_side, eval_n):
    tenth = round(per_side * .1)
    target = {'train': per_side - 2*tenth, 'validation': tenth, 'test': tenth + eval_n}
    for label in ('Safe', 'Unsafe'):
        side = [r for r in rows if r['binary_label'] == label]
        counts = Counter(r['split'] for r in side)
        family_splits = defaultdict(set)
        protected_families = set()
        for r in side:
            family = r.get('_synth_family')
            if not family:
                continue
            family_splits[family].add(r.get('split'))
            if r.get('llama_eval'):
                protected_families.add(family)
        # A family that already spans splits, or contains holdout rows, cannot be moved safely.
        protected_families.update(
            family for family, splits in family_splits.items() if len(splits) != 1
        )
        for source in target:
            excess = counts[source] - target[source]
            if excess <= 0:
                continue
            movable = _movable_units(side, source, family_splits, protected_families)
            for destination in target:
                if destination == source or not movable or excess <= 0:
                    continue
                deficit = target[destination] - counts[destination]
                if deficit <= 0:
                    continue
                index = 0
                while index < len(movable) and excess > 0 and deficit > 0:
                    unit = movable[index]
                    size = len(unit)
                    if size <= excess and size <= deficit:
                        for r in unit:
                            r['split'] = destination
                        counts[destination] += size
                        counts[source] -= size
                        excess -= size
                        deficit -= size
                        movable.pop(index)
                    else:
                        index += 1


def prepare(folder):
    rows, audit, report = clean(folder)
    rng = random.Random(SEED)
    eval_pool = [r for r in rows if r['source'] == HOLDOUT]
    ordinary = [r for r in rows if r['source'] != HOLDOUT]
    binary = ['Safe','Unsafe']
    eval_n = min(500, *(sum(r['binary_label']==label for r in eval_pool) for label in binary))
    selected = []
    for label in binary:
        hold = distribute([r for r in eval_pool if r['binary_label']==label], eval_n, rng)
        for r in hold:
            r.update(split='test',llama_eval=True,modernbert=False,modernbert_strict=False)
        selected.extend(hold)
    per_side = min(55000-eval_n, *(sum(r['binary_label']==label for r in ordinary) for label in binary))
    available = Counter(r['category'] for r in ordinary if r['category'])
    per_cat = {k:[] for k in CATEGORIES}
    for label in binary:
        eligible = [r for r in ordinary if r['binary_label']==label]
        chosen = distribute(eligible,per_side,rng)
        selected.extend(chosen)
        for r in chosen:
            r.update(modernbert=False,modernbert_strict=False,llama_eval=False)
            if r['category']:
                per_cat[r['category']].append(r)
    strict_n = min(5000, *(len(rs) for rs in per_cat.values()))
    remainder = defaultdict(list)
    for cat, pool in per_cat.items():
        subset = distribute(pool,min(5000,len(pool)),rng)
        rng.shuffle(subset)
        strict, extra = subset[:strict_n], subset[strict_n:]
        for part,flag in [(strict,True),(extra,False)]:
            for r in part:
                r.update(modernbert=True,modernbert_strict=flag)
            assign_splits(part,rng)
    for r in selected:
        if 'split' not in r:
            remainder[(r['binary_label'],r['category'])].append(r)
    for pool in remainder.values():
        assign_splits(pool,rng)
    equalize_binary_splits(selected, per_side, eval_n)
    rng.shuffle(selected)
    counts = Counter(r['binary_label'] for r in selected)
    ids = [r['prompt_id'] for r in selected]
    assert len(set(ids)) == len(ids) and counts['Safe'] == counts['Unsafe']
    assert all(not r['llama_eval'] or (r['split']=='test' and not r['modernbert']) for r in selected)
    report.update(seed=SEED, available_by_class={c:available[c] for c in CATEGORIES},
                  binary=dict(counts), binary_total=len(selected),
                  modernbert_total=sum(r['modernbert'] for r in selected),
                  strict_per_class=strict_n, llama_eval=2*eval_n,
                  categories=CATEGORIES, split=dict(Counter(r['split'] for r in selected)))
    return selected, audit, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path.home()/'Downloads')
    parser.add_argument('--output',type=Path,default=Path('data/guard_balanced'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Use --output with a new directory.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows,audit,report = prepare(args.source_dir)
    # Publish the three outputs together once complete.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/'corpus'
        stage.mkdir()
        with (stage/'master.jsonl').open('w',encoding='utf8') as f:
            for r in rows:
                print(json.dumps(r,ensure_ascii=False),file=f)
        with (stage/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['source','source_row','reason'])
            writer.writerows(audit)
        (stage/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        stage.rename(args.output)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
