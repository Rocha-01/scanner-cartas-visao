"""Catálogo, classificação da confiança, OCR (requer Tesseract) e pipeline completa."""

import pytest

from src.config import SAMPLE_IMAGES, Params
from src.acquisition import load_image
from src.models.catalog import CardCatalog, CardInfo, Match
from src.models.identifier import CardIdentifier, Level, classify
from src.models.text import clean_ocr, query_variants
from src.pipeline import ScannerPipeline
from src.synthetic import render_card


def test_busca_exata_ingles_e_portugues(catalog):
    en = catalog.search("lightning bolt")[0]
    assert en.exact and en.card.name_en == "Lightning Bolt"
    pt = catalog.search("RAIO")[0]
    assert pt.exact and pt.language == "pt" and pt.card.name_en == "Lightning Bolt"


def test_busca_aproximada_tolera_erros_de_ocr(catalog):
    m = catalog.search("Lightnirg Bo1t")[0]
    assert not m.exact and m.card.name_en == "Lightning Bolt" and m.score > 0.8


def test_texto_curto_nunca_vira_identificacao():
    card = CardInfo("Mó", "", "", "")
    assert classify(90, [Match(card, "Mó", "pt", 0.8, False)], 0.72, "mm o") == Level.LOW


def test_ambiguo_fica_baixa():
    a, b = CardInfo("Alpha Beast", "", "", ""), CardInfo("Alpha Bear", "", "", "")
    ms = [Match(a, a.name_en, "en", 0.80, False), Match(b, b.name_en, "en", 0.78, False)]
    assert classify(80, ms, 0.72, "Alpha Bea") == Level.LOW


def test_limpeza_e_prefixos_do_ocr():
    assert clean_ocr("“Raio” |") == "Raio"
    assert query_variants("Counterspell 7 UU") == ["Counterspell 7 UU", "Counterspell 7", "Counterspell"]


def test_catalogo_invalido(tmp_path):
    from src.models.catalog import CatalogError
    with pytest.raises(CatalogError):
        CardCatalog.load(tmp_path / "nao_existe.csv")
    bad = tmp_path / "ruim.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="Colunas"):
        CardCatalog.load(bad)


@pytest.mark.ocr
@pytest.mark.parametrize("name", ["Lightning Bolt", "Anel Solar", "Serra Angel"])
def test_ocr_le_o_nome_da_carta(catalog, ocr, name):
    ident = CardIdentifier(catalog, ocr).identify(render_card(name, seed=1))
    assert ident.level == Level.HIGH
    assert name in (ident.best.card.name_en, ident.best.card.name_pt)


@pytest.mark.ocr
def test_ocr_carta_de_cabeca_para_baixo(catalog, ocr):
    import cv2
    ident = CardIdentifier(catalog, ocr).identify(cv2.rotate(render_card("Serra Angel", seed=2), cv2.ROTATE_180))
    assert ident.best is not None and ident.best.card.name_en == "Serra Angel" and ident.upside_down


@pytest.mark.ocr
def test_pipeline_completa_em_amostra(catalog, ocr):
    pipe = ScannerPipeline(catalog=catalog)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "multiplas_02.jpg"), Params())
    assert len(an.cards) == 3
    assert all(c.level in (Level.HIGH, Level.MEDIUM) for c in an.cards)


def test_pipeline_sem_ocr_ainda_detecta(catalog):
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "facil_01.jpg"), Params())
    assert len(an.cards) == 1 and an.cards[0].identification is None
    assert "indisponível" in an.message


def test_pipeline_sem_cartas_mensagem(catalog):
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "negativo_01_mesa_vazia.jpg"), Params())
    assert an.cards == [] and "Nenhuma carta" in an.message


def test_desenho_gera_imagem_do_mesmo_tamanho(catalog):
    from src.visualization import comparison_view, draw_analysis, edges_view, heatmap_view
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    img = load_image(SAMPLE_IMAGES / "multiplas_01.jpg")
    an = pipe.analyze_image(img, Params())
    for out in (draw_analysis(an, Params()), edges_view(an), heatmap_view(an)):
        assert out.shape == img.shape
    assert comparison_view(an, img).shape[0] == 960
