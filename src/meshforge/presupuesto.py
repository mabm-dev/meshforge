"""Presupuesto automatico de triangulos: bajar del objetivo del preset mientras la silueta no cambie.

Sin dependencias de Blender, para poder probarlo fuera. El worker de Blender mide la desviacion entre el
High-Poly y cada candidato EN LAS DOS DIRECCIONES (del Low al High: superficie inventada; del High al Low:
salientes perdidos, como la punta de una lanza) y usa estas funciones para decidir.

Las desviaciones van en % de la diagonal del modelo, como en el Quality Gate (qa.py), que penaliza a partir de
media > 0.35 % y p99 > 1.8 %: las tolerancias de aqui son varias veces mas estrictas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

MODOS_PRESUPUESTO = ("fijo", "auto")


@dataclass(frozen=True)
class ToleranciaSilueta:
    p99_pct: float = 0.20        # peor p99 de las dos direcciones, % de la diagonal
    media_pct: float = 0.05      # peor media de las dos direcciones, % de la diagonal
    minimo_tris: int = 1500      # por debajo, el normal map ya no compensa y los LOD se quedan sin margen
    factor: float = 0.65         # cada intento deja el 65 % de los triangulos del anterior aceptado
    intentos_max: int = 8

    def como_dict(self) -> dict:
        return asdict(self)


def tolerancia_desde_config(cfg: dict) -> ToleranciaSilueta:
    """Las claves `tolerancia_*` del config del worker sustituyen a las de por defecto."""
    base = ToleranciaSilueta()
    return ToleranciaSilueta(
        p99_pct=float(cfg.get("tolerancia_p99_pct", base.p99_pct)),
        media_pct=float(cfg.get("tolerancia_media_pct", base.media_pct)),
        minimo_tris=int(cfg.get("tolerancia_minimo_tris", base.minimo_tris)),
        factor=float(cfg.get("tolerancia_factor", base.factor)),
        intentos_max=int(cfg.get("tolerancia_intentos", base.intentos_max)),
    )


def peor_desviacion(desviacion: dict) -> tuple[float, float]:
    """(peor media, peor p99) de las dos direcciones."""
    direcciones = [desviacion.get("bajo_a_alto") or {}, desviacion.get("alto_a_bajo") or {}]
    media = max(float(d.get("mean_pct_diag", 0.0)) for d in direcciones)
    p99 = max(float(d.get("p99_pct_diag", 0.0)) for d in direcciones)
    return media, p99


def dentro_de_tolerancia(desviacion: dict, tol: ToleranciaSilueta) -> bool:
    media, p99 = peor_desviacion(desviacion)
    return media <= tol.media_pct and p99 <= tol.p99_pct


def siguiente_objetivo(tris_actuales: int, tol: ToleranciaSilueta) -> int | None:
    """El siguiente candidato, o None si bajaria del minimo."""
    nuevo = int(tris_actuales * tol.factor)
    return nuevo if nuevo >= tol.minimo_tris else None


def buscar_presupuesto(tris_iniciales: int, probar, resolver, tol: ToleranciaSilueta) -> dict:
    """Bucle de busqueda, independiente de Blender.

    `probar(objetivo)` crea un candidato a partir del ultimo aceptado y devuelve (tris_reales, desviacion);
    `resolver(aceptado)` lo conserva (y pasa a ser el nuevo punto de partida) o lo tira. Se para en el primer
    candidato que se sale de la tolerancia, al llegar al minimo o al agotar los intentos.
    """
    elegidos = tris_iniciales
    pasos: list[dict] = []
    for _ in range(tol.intentos_max):
        objetivo = siguiente_objetivo(elegidos, tol)
        if objetivo is None:
            break
        tris, desviacion = probar(objetivo)
        media, p99 = peor_desviacion(desviacion)
        ok = dentro_de_tolerancia(desviacion, tol) and tris < elegidos
        pasos.append({"objetivo": objetivo, "tris": tris, "peor_media_pct": round(media, 4),
                      "peor_p99_pct": round(p99, 4), "decision": "aceptado" if ok else "descartado"})
        resolver(ok)
        if not ok:
            break
        elegidos = tris
    return {"tris_iniciales": tris_iniciales, "tris_elegidos": elegidos, "pasos": pasos, "tolerancia": tol.como_dict()}
