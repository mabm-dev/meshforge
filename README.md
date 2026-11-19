# MeshForge

**Pipeline comercial de optimización 3D Game-Ready sobre salidas de TRELLIS.2 (y lanzador integrado para ComfyUI).**

Convierte mallas *high-poly* generadas por IA (como la **Receta F2 de TRELLIS.2** de ~1,5M caras y 80–120 MB) en **assets listos para producción en Unity, Unreal Engine y Godot**: topología limpia, UVs sin solapamientos, mapas PBR horneados (*Normal*, *AO*, *Albedo*, *Roughness/Metallic* + *Unity Mask Map*), pivote al suelo, LODs y comparador visual 3D.

---

## Por qué existe MeshForge

TRELLIS.2 (licencia MIT) genera geometría y texturas PBR excelentes a `1536` con `RemeshMesh 1024 udf + qef`, pero su salida en bruto no entra en un videojuego:
- **1,5M de caras y ~100 MB por prop** (inviable en tiempo real / VR).
- **El decimado directo a 8k caras con `midpoint` destruye la malla** (esquirlas, huecos y textura revuelta — comprobado en prueba U1).
- Falta normalización de escala, pivote en la base, empaquetado PBR para Unity URP/HDRP y validación de calidad.

**MeshForge** resuelve ese cuello de botella en dos modos:
1. **Post-proceso directo (`meshforge refine modelo.glb`)**: toma cualquier `.glb` *high-poly* de TRELLIS.2 y genera el paquete *Game-Ready*.
2. **Lanzador + Mejora (`meshforge generate imagen.png`)**: envía la imagen a ComfyUI con la Receta F2 (TRELLIS.2 `bf16`/`int8`, reparto multi-GPU), descarga el GLB y ejecuta el pipeline de refinado automáticamente.

---

## Arquitectura del Pipeline

```text
[Imagen] ──(opcional: ComfyUI TRELLIS.2 Receta F2)──▶ [High-Poly GLB (~1.5M tris)]
                                                              │
   1. Diagnóstico y limpieza (trimesh)                        ▼
      · Escala real en metros + pivote automático en la base (Y=0)
      · Eliminación de componentes sueltos / caras degeneradas
                                                              │
   2. Retopología / Decimado inteligente por perfil           ▼
      · Hard-surface / Arquitectura: QEM multi-etapa con pesos de arista
        (1.5M → 150k → 30k → target) preservando crestas y planos
      · Orgánico / Personajes: AutoRemesher (MIT) / QuadriFlow (quads limpios)
                                                              │
   3. UV Unwrapping limpio (xatlas · MIT)                     ▼
      · Sin solapamientos, padding seguro contra bleeding en mipmaps
                                                              │
   4. Baking PBR High-Poly → Low-Poly (Blender Headless Cycles)▼
      · Base Color (Albedo), Tangent Normal (OpenGL/DirectX), AO, Roughness, Metallic
      · Empaquetado automático Unity URP/HDRP Mask Map (R=Met, G=AO, A=Smoothness)
                                                              │
   5. Exportación + LODs + Visor Comparativo                  ▼
      · FBX (-Z adelante / +Y arriba para Unity) + GLB optimizado
      · Reporte JSON de métricas + Visor Three.js (High-Poly vs Low-Poly)
```

---

## Licencias Comerciales (UE / España)

Todas las piezas del núcleo se eligen para permitir **uso comercial en juegos y venta como producto/SaaS desde la UE**:
- **TRELLIS.2 / Pixal3D:** MIT (vía nodos nativos de ComfyUI, sin `nvdiffrast`/`nvdiffrec` no comerciales).
- **xatlas:** MIT.
- **trimesh / Pillow / NumPy / httpx:** MIT / BSD.
- **AutoRemesher:** MIT.
- **Blender (ejecución externa por CLI `--background`):** proceso independiente (no enlazado como librería).
- Descartados por licencia en la UE: Hunyuan3D 2.x, UltraShape, UltraTex (FLUX.2 Klein).

---

## Estructura del Repositorio

```text
meshforge/
├── docs/
│   └── INVESTIGACION_Y_ARQUITECTURA.md   # Estudio técnico, benchmarks y hoja de ruta
├── src/
│   └── meshforge/
│       ├── __init__.py
│       ├── cli.py                        # Interfaz CLI (refine / generate / inspect)
│       ├── presets.py                    # Presets: mobile, unity_prop, hero, architecture
│       ├── comfy_launcher.py             # Cliente ComfyUI para lanzar TRELLIS.2 (Receta F2)
│       └── pipeline.py                   # Orquestador de limpieza, retopo, UV y baking
├── viewer/
│   └── index.html                        # Visor comparativo High-Poly vs Low-Poly (Three.js)
├── pyproject.toml
└── README.md
```

---

## Primeros pasos

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .

# Inspeccionar un GLB existente
meshforge inspect ruta/al/modelo.glb

# Abrir el visor comparativo
python -m http.server 8765 -d viewer
```
