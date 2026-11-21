"""Presupuesto automatico de triangulos y control de silueta para LODs.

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


@dataclass(frozen=True)
class ToleranciaLOD:
    """Tolerancia de silueta para un nivel de detalle (mas holgada que LOD0, pero evita colapsos)."""
    p99_pct: float = 1.80
    media_pct: float = 0.35
    minimo_tris: int = 300
    ratio_max_anterior: float = 0.60  # si no ahorra al menos un 40 % respecto al nivel anterior, no merece la pena
    paso_subida: float = 1.35         # multiplicador de triangulos cuando un intento se rompe
    intentos_max: int = 5

    def como_dict(self) -> dict:
        return asdict(self)


def tolerancia_lod_por_defecto(
    nivel: int,
    cfg: dict | None = None,
    *,
    base_media_pct: float = 0.0,
    base_p99_pct: float = 0.0,
) -> ToleranciaLOD:
    """Tolerancia razonable segun el nivel de LOD (LOD1 mas estricto, LOD2+ mas holgado).

    Si el propio LOD0 ya parte de una desviacion base (p. ej. al cerrar cavidades internas con voxel remesh),
    suma margen sobre esa linea base en vez de pedir menos desviacion que el propio LOD0.
    """
    cfg = cfg or {}
    if nivel <= 1:
        base = ToleranciaLOD(
            p99_pct=max(1.80, round(base_p99_pct + 1.00, 4)),
            media_pct=max(0.35, round(base_media_pct + 0.25, 4)),
        )
    else:
        base = ToleranciaLOD(
            p99_pct=max(2.60, round(base_p99_pct + 1.80, 4)),
            media_pct=max(0.55, round(base_media_pct + 0.40, 4)),
        )
    pref = f"lod{nivel}_"
    return ToleranciaLOD(
        p99_pct=float(cfg.get(f"{pref}p99_pct", cfg.get("lod_p99_pct", base.p99_pct))),
        media_pct=float(cfg.get(f"{pref}media_pct", cfg.get("lod_media_pct", base.media_pct))),
        minimo_tris=int(cfg.get("lod_minimo_tris", base.minimo_tris)),
        ratio_max_anterior=float(cfg.get("lod_ratio_max_anterior", base.ratio_max_anterior)),
        paso_subida=float(cfg.get("lod_paso_subida", base.paso_subida)),
        intentos_max=int(cfg.get("lod_intentos_max", base.intentos_max)),
    )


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


def dentro_de_tolerancia(desviacion: dict, tol: ToleranciaSilueta | ToleranciaLOD) -> bool:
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


def buscar_lod(
    objetivo_inicial: int,
    tris_anterior: int,
    probar,
    resolver,
    tol: ToleranciaLOD,
    probar_alternativa=None,
) -> dict:
    """Busca el primer candidato valido para un nivel de LOD subiendo triangulos si se rompe la silueta.

    - `probar(objetivo)` decima desde LOD0 y devuelve `(tris_reales, desviacion)`.
    - `probar_alternativa(objetivo)` (opcional) prueba desde la malla alta (voxel/pre-QEM) cuando el
      candidato desde LOD0 falla la tolerancia; si pasa, se acepta con origen `"base_alta"`.
    - `resolver(aceptado, origen)` conserva o descarta los candidatos creados en cada paso.
    - Si ningun intento pasa por debajo de `tris_anterior * ratio_max_anterior`, devuelve `aceptado=False`.
    """
    techo = int(tris_anterior * tol.ratio_max_anterior)
    objetivo = max(tol.minimo_tris, int(objetivo_inicial))
    intentos: list[dict] = []

    if objetivo >= techo:
        return {
            "aceptado": False,
            "motivo": "sin_margen_respecto_al_nivel_anterior",
            "techo_tris": techo,
            "intentos": intentos,
            "tolerancia": tol.como_dict(),
        }

    for _ in range(tol.intentos_max):
        if objetivo >= techo:
            break

        tris, desv = probar(objetivo)
        media, p99 = peor_desviacion(desv)
        ok = dentro_de_tolerancia(desv, tol) and tris < techo
        intentos.append({
            "objetivo": objetivo,
            "origen": "lod0",
            "tris": tris,
            "peor_media_pct": round(media, 4),
            "peor_p99_pct": round(p99, 4),
            "decision": "aceptado" if ok else "descartado",
        })
        if ok:
            resolver(True, "lod0")
            return {
                "aceptado": True,
                "origen": "lod0",
                "tris": tris,
                "desviacion": desv,
                "peor_media_pct": round(media, 4),
                "peor_p99_pct": round(p99, 4),
                "intentos": intentos,
                "tolerancia": tol.como_dict(),
            }
        resolver(False, "lod0")

        if probar_alternativa is not None:
            tris_alt, desv_alt = probar_alternativa(objetivo)
            media_alt, p99_alt = peor_desviacion(desv_alt)
            ok_alt = dentro_de_tolerancia(desv_alt, tol) and tris_alt < techo
            intentos.append({
                "objetivo": objetivo,
                "origen": "base_alta",
                "tris": tris_alt,
                "peor_media_pct": round(media_alt, 4),
                "peor_p99_pct": round(p99_alt, 4),
                "decision": "aceptado" if ok_alt else "descartado",
            })
            if ok_alt:
                resolver(True, "base_alta")
                return {
                    "aceptado": True,
                    "origen": "base_alta",
                    "tris": tris_alt,
                    "desviacion": desv_alt,
                    "peor_media_pct": round(media_alt, 4),
                    "peor_p99_pct": round(p99_alt, 4),
                    "intentos": intentos,
                    "tolerancia": tol.como_dict(),
                }
            resolver(False, "base_alta")

        siguiente = max(objetivo + 1, int(round(objetivo * tol.paso_subida)))
        if siguiente >= techo:
            ultimo = techo - 1
            if objetivo < ultimo and (ultimo - objetivo) >= max(50, int(techo * 0.03)):
                objetivo = ultimo
            else:
                break
        else:
            objetivo = siguiente

    return {
        "aceptado": False,
        "motivo": "silueta_fuera_de_tolerancia",
        "techo_tris": techo,
        "intentos": intentos,
        "tolerancia": tol.como_dict(),
    }
