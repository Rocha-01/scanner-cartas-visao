"""Catálogo local de nomes de cartas (inglês e português) e busca aproximada do texto lido pelo OCR.

O arquivo `data_samples/catalogo_cartas.csv.gz` foi exportado do banco do JARVIS-MTG, que por sua vez vem dos
dados em massa da Scryfall (ver Créditos no README). A busca:

1. nome exato após normalização (sem acentos, pontuação e espaços)  -> score 1.0;
2. senão, pré-seleciona candidatos por trigramas em comum e ordena pela similaridade de
   `difflib.SequenceMatcher` (0..1).
"""

from __future__ import annotations

import csv
import difflib
import gzip
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .text import compact, normalize


class CatalogError(RuntimeError):
    pass


@dataclass(frozen=True)
class CardInfo:
    name_en: str
    name_pt: str
    type_line: str
    mana_cost: str


@dataclass
class Match:
    card: CardInfo
    matched_name: str     # nome que casou com o texto (em inglês ou português)
    language: str         # "en" | "pt"
    score: float          # 0..1
    exact: bool

    @property
    def is_face(self) -> bool:
        """O texto casou com UMA face de carta dupla ("Lightning Bolt" em "Emeritus of Conflict // Lightning Bolt")."""
        return "//" in (self.card.name_en if self.language == "en" else self.card.name_pt) and "//" not in self.matched_name


def _trigrams(s: str) -> set[str]:
    s = f"  {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


class CardCatalog:
    def __init__(self, cards: list[CardInfo]):
        if not cards:
            raise CatalogError("O catálogo está vazio.")
        self.cards = cards
        self._exact: dict[str, list[tuple[int, str, str]]] = defaultdict(list)   # chave -> (carta, idioma, nome)
        self._names: list[tuple[str, int, str, str]] = []          # (compact, card_idx, lang, display)
        self._index: dict[str, list[int]] = defaultdict(list)      # trigrama -> posições em _names
        for i, c in enumerate(cards):
            seen: set[str] = set()
            for lang, name in (("en", c.name_en), ("pt", c.name_pt)):
                if not name:
                    continue
                # Cartas de duas faces/divididas ("Accursed Witch // Infectious Curse"): a carta física mostra só
                # o nome de UMA face no topo, então cada face também é indexada sozinha.
                variants = [name] + ([f.strip() for f in name.split("//")] if "//" in name else [])
                for display in variants:
                    key = compact(display)
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    self._exact[key].append((i, lang, display))
                    pos = len(self._names)
                    self._names.append((key, i, lang, display))
                    for tg in _trigrams(key):
                        self._index[tg].append(pos)

    @classmethod
    def load(cls, path: str | Path) -> "CardCatalog":
        p = Path(path)
        if not p.is_file():
            raise CatalogError(f"Catálogo não encontrado: {p}")
        opener = gzip.open if p.suffix == ".gz" else open
        try:
            with opener(p, "rt", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                missing = {"nome_en", "nome_pt", "tipo", "custo"} - set(reader.fieldnames or [])
                if missing:
                    raise CatalogError(f"Colunas ausentes no catálogo: {sorted(missing)}")
                cards = [CardInfo(r["nome_en"], r["nome_pt"], r["tipo"], r["custo"]) for r in reader]
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            raise CatalogError(f"Catálogo ilegível ({p.name}): {e}") from e
        return cls(cards)

    def __len__(self) -> int:
        return len(self.cards)

    def search(self, text: str, limit: int = 5) -> list[Match]:
        key = compact(text)
        if len(key) < 3:
            return []
        results: dict[int, Match] = {}
        for idx, lang, display in self._exact.get(key, []):
            results[idx] = Match(self.cards[idx], display, lang, 1.0, True)   # a face/nome que casou, não o nome todo

        # Pré-seleção por trigramas: só compara a fundo os 150 nomes com mais trigramas em comum.
        counts: Counter[int] = Counter()
        for tg in _trigrams(key):
            for pos in self._index.get(tg, ()):
                counts[pos] += 1
        matcher = difflib.SequenceMatcher(autojunk=False)
        matcher.set_seq2(key)
        for pos, _ in counts.most_common(150):
            cand_key, idx, lang, display = self._names[pos]
            matcher.set_seq1(cand_key)
            score = matcher.ratio()
            prev = results.get(idx)
            if prev is None or (not prev.exact and score > prev.score):
                results[idx] = Match(self.cards[idx], display, lang, score, False)
        # empate: o nome completo de uma carta vem antes da face de outra carta com o mesmo nome
        return sorted(results.values(), key=lambda m: (m.exact, m.score, not m.is_face), reverse=True)[:limit]

    def random_names(self, n: int, seed: int = 0, lang: str = "en") -> list[str]:
        import random

        rng = random.Random(seed)
        pool = []
        for c in self.cards:
            name = c.name_en if lang == "en" else c.name_pt
            if name and "//" not in name and 4 <= len(name) <= 22 and normalize(name).replace(" ", "").isalpha():
                pool.append(name)
        return rng.sample(sorted(set(pool)), n)
