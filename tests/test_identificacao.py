"""Catálogo, classificação da confiança, OCR (requer Tesseract) e pipeline completa."""

import pytest

from src.config import SAMPLE_IMAGES, SAMPLE_SYNTH, Params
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
    an = pipe.analyze_image(load_image(SAMPLE_SYNTH / "multiplas_02.jpg"), Params())
    assert len(an.cards) == 3
    assert all(c.level in (Level.HIGH, Level.MEDIUM) for c in an.cards)


def test_pipeline_sem_ocr_ainda_detecta(catalog):
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    an = pipe.analyze_image(load_image(SAMPLE_SYNTH / "facil_01.jpg"), Params())
    assert len(an.cards) == 1 and an.cards[0].identification is None
    assert "indisponível" in an.message


def test_pipeline_sem_cartas_mensagem(catalog):
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    an = pipe.analyze_image(load_image(SAMPLE_SYNTH / "negativo_01_mesa_vazia.jpg"), Params())
    assert an.cards == [] and "Nenhuma carta" in an.message


def test_desenho_gera_imagem_do_mesmo_tamanho(catalog):
    from src.visualization import comparison_view, draw_analysis, edges_view, heatmap_view
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    img = load_image(SAMPLE_SYNTH / "multiplas_01.jpg")
    an = pipe.analyze_image(img, Params())
    for out in (draw_analysis(an, Params()), edges_view(an), heatmap_view(an)):
        assert out.shape == img.shape
    assert comparison_view(an, img).shape[0] == 960


# ---------------------------------------------------------------------------------------------------- fotos reais
def _names(an):
    return {c.identification.best.matched_name for c in an.cards if c.identification and c.identification.best}


@pytest.mark.ocr
def test_real_grade_de_15_cartas(catalog, ocr):
    """Grade de cartas digitalizadas: cada carta é encontrada pela hierarquia de contornos e lida pelo título."""
    pipe = ScannerPipeline(catalog=catalog)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "91xdX91Fg6L.jpg"), Params())
    names = _names(an)
    assert len(an.cards) == 15
    assert len(names) >= 13
    assert {"Counterspell", "Opt", "Accursed Witch", "Callaphe, Beloved of the Sea"} <= names


@pytest.mark.ocr
def test_real_foto_de_produto_cartas_sobrepostas(catalog, ocr):
    pipe = ScannerPipeline(catalog=catalog)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "91e1eEo2AoL.jpg"), Params())
    assert _names(an) == {"Magitek Scythe", "Seymour Flux", "Ultimecia, Temporal Threat", "Deadly Embrace",
                          "Xande, Dark Mage"}


@pytest.mark.ocr
def test_real_carta_antiga_titulo_branco(catalog, ocr):
    pipe = ScannerPipeline(catalog=catalog)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "Bee_Sting_card_from_Portal-354x472_large.jpg"), Params())
    assert _names(an) == {"Bee Sting"}


@pytest.mark.ocr
def test_real_nome_fora_do_catalogo_nao_vira_outra_carta(catalog, ocr):
    """'Investigador de Segredos' é lido, mas não existe nos dados da Scryfall: nada pode ser exibido como certo."""
    pipe = ScannerPipeline(catalog=catalog)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "dfc-1.jpg"), Params())
    assert len(an.cards) == 1 and _names(an) == set()
    assert "Investigador de Segredos" in an.cards[0].identification.ocr_text


def test_real_baixa_resolucao_nao_inventa_nomes(catalog):
    """Cartas com ~95 px de largura: detectadas, mas o OCR nem é tentado (nome com ~5 px)."""
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "images (1).jpg"), Params())
    assert len(an.cards) >= 8 and _names(an) == set()


def test_catalogo_indexa_cada_face_de_carta_dupla(catalog):
    m = catalog.search("Accursed Witch")[0]
    assert m.exact and m.matched_name == "Accursed Witch" and "//" in m.card.name_en
