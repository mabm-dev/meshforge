"""Presupuesto automatico de triangulos (src/meshforge/presupuesto.py): la decision, sin Blender."""

from meshforge.presupuesto import (
    MODOS_PRESUPUESTO,
    ToleranciaSilueta,
    buscar_presupuesto,
    dentro_de_tolerancia,
    peor_desviacion,
    siguiente_objetivo,
    tolerancia_desde_config,
)


def _desv(media_bajo, p99_bajo, media_alto, p99_alto):
    return {"bajo_a_alto": {"mean_pct_diag": media_bajo, "p99_pct_diag": p99_bajo},
            "alto_a_bajo": {"mean_pct_diag": media_alto, "p99_pct_diag": p99_alto}}


def test_modos():
    assert MODOS_PRESUPUESTO == ("fijo", "auto")


def test_peor_de_las_dos_direcciones():
    assert peor_desviacion(_desv(0.01, 0.05, 0.03, 0.02)) == (0.03, 0.05)


def test_tolerancia_por_defecto():
    tol = ToleranciaSilueta()
    assert dentro_de_tolerancia(_desv(0.01, 0.10, 0.02, 0.15), tol)
    assert not dentro_de_tolerancia(_desv(0.01, 0.10, 0.02, 0.21), tol)   # p99 de lo perdido
    assert not dentro_de_tolerancia(_desv(0.06, 0.10, 0.02, 0.10), tol)   # media


def test_no_baja_del_minimo():
    tol = ToleranciaSilueta(minimo_tris=1500, factor=0.65)
    assert siguiente_objetivo(25_000, tol) == 16_250
    assert siguiente_objetivo(2_000, tol) is None


def test_config_sustituye_lo_que_trae():
    tol = tolerancia_desde_config({"tolerancia_p99_pct": 0.5, "tolerancia_minimo_tris": 800})
    assert tol.p99_pct == 0.5 and tol.minimo_tris == 800
    assert tol.media_pct == ToleranciaSilueta().media_pct


def _simular(curva, tol):
    """curva: tris -> (media, p99) en las dos direcciones. Devuelve el resultado y las decisiones."""
    decisiones = []

    def probar(objetivo):
        media, p99 = curva(objetivo)
        return objetivo, _desv(media, p99, media, p99)

    info = buscar_presupuesto(25_000, probar, decisiones.append, tol)
    return info, decisiones


def test_se_para_en_el_primero_que_se_sale():
    # El error crece al bajar: por debajo de 5.000 se pasa de 0.20 % de p99.
    curva = lambda t: (0.01, 0.10 if t >= 5_000 else 0.30)
    info, decisiones = _simular(curva, ToleranciaSilueta())
    assert info["tris_elegidos"] == 6_865          # 25.000 -> 16.250 -> 10.562 -> 6.865, y 4.462 se sale
    assert decisiones == [True, True, True, False]
    assert info["pasos"][-1]["decision"] == "descartado"


def test_un_modelo_sobrado_llega_al_minimo():
    info, decisiones = _simular(lambda t: (0.001, 0.01), ToleranciaSilueta(minimo_tris=1500))
    assert info["tris_elegidos"] == 1_885          # el siguiente (1.225) bajaria del minimo
    assert all(decisiones)


def test_si_no_se_puede_bajar_se_queda_el_del_preset():
    # Malla que el QEM no consigue reducir (devuelve los mismos triangulos): no se acepta.
    decisiones = []
    info = buscar_presupuesto(77_000, lambda objetivo: (77_000, _desv(0, 0, 0, 0)), decisiones.append,
                              ToleranciaSilueta())
    assert info["tris_elegidos"] == 77_000 and decisiones == [False]


def test_el_informe_lleva_la_tolerancia():
    info, _ = _simular(lambda t: (0.001, 0.01), ToleranciaSilueta())
    assert info["tolerancia"]["p99_pct"] == ToleranciaSilueta().p99_pct


def test_el_worker_solo_rehace_con_voxel_si_el_qem_se_atasca():
    """Plan B de mallas rotas: el voxel remesh solo entra si el QEM se queda por encima del objetivo x 1,15,
    y solo se queda con el resultado si deja menos triangulos. Lectura del codigo: el worker necesita Blender."""
    from pathlib import Path
    fuente = (Path(__file__).resolve().parents[1] / "src" / "meshforge" / "blender_worker.py").read_text(encoding="utf-8")
    assert "UMBRAL_ATASCO_QEM = 1.15" in fuente
    assert "tris_qem > objetivo * UMBRAL_ATASCO_QEM" in fuente
    assert "if tris_voxel < tris_qem:" in fuente
    assert '"base": base_info,' in fuente
