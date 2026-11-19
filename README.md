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
│       ├── blender_worker.py             # Worker Blender headless (QEM multi-etapa + Planar + Cycles GPU PBR bake)
│       ├── cli.py                        # Interfaz CLI (refine / generate / inspect / presets)
│       ├── comfy_launcher.py             # Cliente ComfyUI para lanzar TRELLIS.2 (Receta F2)
│       ├── pipeline.py                   # Orquestador High-Poly -> Game-Ready
│       ├── presets.py                    # Presets: unity_architecture, unity_prop, unity_hero, mobile_vr, unreal_prop
│       ├── remote_runner.py              # Ejecucion remota en la torre por SSH/SCP (runner por defecto)
│       └── textures.py                   # Empaquetado Unity URP/HDRP Mask Map (R=Met, G=AO, A=Smoothness)
├── tests/
│   └── test_meshforge.py                 # Tests unitarios rapidos (sin GPU ni Blender)
├── viewer/
│   └── index.html                        # Visor comparativo High-Poly vs Low-Poly (Three.js)
├── workflows/
│   └── trellis2_una_imagen_api.json      # Plantilla ComfyUI nativa TRELLIS.2 / Pixal3D (MIT)
├── pyproject.toml
└── README.md
```

---

## Uso (ejecución en la torre por defecto)

Por defecto `meshforge refine` ejecuta Blender **en remoto en la torre (`bigpc-torre`) por SSH** para no cargar el portátil:

```powershell
# 1) Refinar un GLB de TRELLIS.2 enviandolo a la torre (cuando este libre)
python -m meshforge.cli refine ruta\modelo_F2.glb --preset unity_architecture --ssh-host bigpc-torre

# 2) Si el GLB ya esta en la torre (ej. ComfyUI\output\3d\), evitar subirlo por SCP:
python -m meshforge.cli refine torre_cuadrada.glb --remote-input "D:\IA\ComfyUI_045\ComfyUI\output\3d\v042_m_torre_cuadrada_F2_bf16.glb"

# 3) Lanzar TRELLIS.2 (Receta F2) en ComfyUI de la torre + refine automatico:
python -m meshforge.cli generate imagen.png --preset unity_architecture

# 4) Ejecutar en la propia torre o servidor GPU en la nube (RunPod/Modal):
python -m meshforge.cli refine modelo_F2.glb --runner local --preset unity_architecture

# Abrir el visor comparativo High-Poly (A) vs Game-Ready (B)
python -m http.server 8765 -d viewer
```
