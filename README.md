# MeshForge

**Optimizador universal de activos 3D High-Poly → Game-Ready para Unity, Unreal Engine y Godot.**

Convierte cualquier malla 3D pesada generada por IA o escaneo (**TRELLIS.2, Meshy, Tripo3D, Rodin, Polycam, ZBrush/Blender sculpts** en `.glb`, `.gltf`, `.fbx` u `.obj`) en un **paquete listo para motor de videojuego**: topología limpia, doble canal UV (`UVMap` + `UV2 Lightmap`), colisionador ligero (`UCX_`), mapas PBR 4K/2K horneados, *delighting* opcional, *Unity Mask Map*, script de auto-importación a Prefab en 1 clic (`MeshForgeAutoImporter.cs`) y **Quality Gate automático (0–100)**.

> **Sin dependencia obligatoria de ComfyUI ni servidores en la nube:** funciona 100% sobre cualquier archivo 3D de entrada (`meshforge refine` / `meshforge batch`), con ejecución local o remota por SSH en tu torre GPU.

---

## Qué entrega por cada asset

```text
output/<nombre>/
├── <nombre>_game_ready.glb          # GLB ligero (WebP 92%) con AO geometrico fusionado
├── <nombre>_unity_LOD0.fbx          # FBX Unity (-Z adelante / +Y arriba, pivote en suelo Y=0, UV1+UV2)
├── <nombre>_unity_LOD1.fbx          # Nivel de detalle medio compartiendo mismas UVs/texturas
├── <nombre>_unity_LOD2.fbx          # Nivel de detalle lejano
├── <nombre>_collider.fbx            # Colisionador convexo ligero (~150-320 tris, convencion UCX_)
├── <nombre>_preview_compare.png     # Render estudio High-Poly (izq) vs Game-Ready (der)
├── <nombre>_report.json             # Metricas, desviacion de silueta BVH y nota QA (0-100)
├── meshforge_manifest.json          # Manifiesto para importar el Prefab en 1 clic en Unity
└── textures/
    ├── <nombre>_albedo.png          # Base Color (con delighting opcional)
    ├── <nombre>_normal.png          # Tangent Normal (OpenGL Unity/Godot o DirectX Unreal)
    ├── <nombre>_orm.png             # R=AO (fusionado con AO geometrico), G=Roughness, B=Metallic
    ├── <nombre>_ao_geo.png          # Ambient Occlusion geometrico horneado del High-Poly
    ├── <nombre>_unity_mask_map.png  # Unity URP/HDRP Mask Map (R=Met, G=AO, B=0, A=Smoothness)
    └── <nombre>_pbr_sheet.png       # Hoja de contacto 2x2 para inspeccion visual PBR
```

---

## Importación en 1 clic dentro de Unity

1. Copia [unity/Editor/MeshForgeAutoImporter.cs](unity/Editor/MeshForgeAutoImporter.cs) a `Assets/Editor/` en tu proyecto Unity (solo una vez).
2. Arrastra cualquier carpeta de salida de MeshForge dentro de `Assets/`.
3. Selecciona esa carpeta y pulsa **`Tools → MeshForge → Build Prefab From Selected Folder`**:
   - Configura automáticamente `normal.png` como *Normal Map* y `unity_mask_map.png` como lineal.
   - Crea el Material **URP Lit / HDRP Lit / Standard** con todas las texturas conectadas.
   - Crea el **Prefab** con `LODGroup` (`LOD0`/`LOD1`/`LOD2`) y `MeshCollider` ligero ya asignados.

---

## Comandos principales

```powershell
# Comprobar si la torre GPU esta libre antes de lanzar
python -m meshforge.cli tower-status

# Optimizar un GLB/FBX/OBJ en la torre (por defecto aborta si la GPU esta ocupada y limpia temporales)
python -m meshforge.cli refine ruta\modelo.glb --preset unity_architecture --delight 0.25

# Procesar una carpeta entera con cache SHA256 y galeria HTML comparativa
python -m meshforge.cli batch ruta\carpeta_3d --out output\lote --preset unity_architecture

# Ejecutar en local (en la propia torre o PC del usuario, sin SSH)
python -m meshforge.cli refine ruta\modelo.glb --runner local --preset unity_architecture

# Auditar la nota QA (0-100) de un resultado existente
python -m meshforge.cli qa output\torre\modelo_report.json

# Abrir el visor comparativo High-Poly (A) vs Game-Ready (B)
python -m http.server 8765 -d viewer
```

---

## Edificios de Fulgor a 40.000 triángulos (`fulgor_edificio_40k`)

El método de edificios que Miguel aprobó el 23-nov-2026 (vivienda sencilla vista en el juego). No usa el QEM ni los LOD de
`blender_worker.py`: lo hacen `edificio_40k.py` y `blender_edificio_40k.py`, copiando la lógica de
`Tools/Blender/edificio_trellis_a_fbx.py` (modo `juego`) y `Tools/Blender/reducir_meshopt.py` de Fulgor Medieval.

1. **TRELLIS.2** en el ComfyUI de la torre, perfil H3 (`comfy_launcher.config_edificio_40k`): textura a 24 pasos, forma a 1536
   a 20, remallado 1024 `udf` + `qef` sin suavizado, `DecimateMesh` 700.000 `midpoint`, color desde los vóxeles con
   `reference_mesh` a 4096 y relieve a 4096.
2. **Intermedia de 100.000** en Blender: remallado por vóxeles, suavizado 2, UV por agrupación de caras, color por rayos desde
   2 cm fuera de la baja y relieve horneado desde la de 700.000 (Cycles en GPU).
3. **meshoptimizer a 40.000** (`gltfpack -noq -kn -kv -si <ratio> -se 0.05`, en `D:\IA\gltfpack\gltfpack.exe` o
   `MESHFORGE_GLTFPACK`) y Weighted Normal (keep_sharp, peso 50). Nada de Decimate de Blender ni presupuesto por silueta.
4. **Salida**: `SM_<Nombre>.fbx` (-Z adelante, Y arriba, `FACE`), `T_<Nombre>_BaseColor.png`, `T_<Nombre>_Normal.png`,
   `<Nombre>_game_ready.glb` (visor), `<Nombre>_preview_compare.png`, `<Nombre>_report.json` y `meshforge_manifest.json`.

La puerta no se adivina. Sin `--puerta` se para tras renderizar las cuatro vistas (`vistas/alta_menosY.png`, `alta_masX.png`,
`alta_masY.png`, `alta_menosX.png`) y deja `edificio_estado.json` con `"fase": "elegir_puerta"`; se termina con la vista en la
que se ve la fachada, que acaba en −Y:

```powershell
python -m meshforge.cli edificio ed_vivienda_sencilla.png -o salida\vivienda
python -m meshforge.cli edificio --continuar salida\vivienda --puerta=-Y
# o de una vez, si ya se sabe:  ... edificio ed_vivienda_sencilla.png -o salida\vivienda --puerta=masX
# por refine (lo que lanza el panel):  refine <imagen> --preset fulgor_edificio_40k --runner local [--puerta=-Y]
```

`--puerta=-Y` lleva el `=` porque argparse toma un `-Y` suelto por una opción (también vale `menosY`, `masX`...). Si la
carpeta ya tiene las vistas de la misma entrada, `refine` con `--puerta` no vuelve a generar. La entrada puede ser también
el GLB de 700.000 ya generado.

## Triángulos automáticos (`--presupuesto auto`)

Con `--presupuesto auto` el objetivo del preset es el **máximo**: MeshForge baja de ahí (cada paso al 65 %) mientras la
silueta no cambie, midiendo la desviación entre el High-Poly y cada candidato **en las dos direcciones** (superficie
inventada y salientes perdidos). Se para en el primer candidato que pasa de p99 0,20 % o media 0,05 % de la diagonal
del modelo, o en 1.500 triángulos. Medido en la torre el 20-nov: la lanza bajaría a ~1.900 triángulos; el casco y el
escudo, a ~4.500 (el escudo se rompe por debajo de 3.000 y el corte lo evita). Las tolerancias se cambian con las
claves `tolerancia_*` del config del worker (`presupuesto.py`). Los LOD nunca bajan de 300 triángulos.

## Plan B para mallas rotas (voxel remesh)

Si el QEM se queda por encima del objetivo x 1,15 (típico de cuerpos y monturas de TRELLIS: miles de trozos y aristas
con 3 o más caras), la base del Low-Poly se rehace con un voxel remesh del 0,1 % de la diagonal y se reduce desde ahí;
el bake sigue saliendo del original. Torre, 20-nov: cuerpo de Rodrigo 77.254 → 24.923 tris, QA 60 → 92; otro cuerpo
y dos monturas, de 100-131k a ~25k con QA 89-95. Cuesta 35-75 s más. Las piezas que el QEM ya reduce no cambian.

## UV con xatlas

Si el Python de Blender encuentra `xatlas` (por ejemplo instalado aparte con
`pip install --target <carpeta> xatlas` y `MESHFORGE_BLENDER_DEPS=<carpeta>`), el UVMap se hace con xatlas empaquetando
a la resolución real de la textura, sin partir la malla por las costuras. Con la lanza de la prueba, el atlas pasó de
aprovechar el 33 % al 59 % (QA 87 → 100).

## Licencias Comerciales (UE / España)

Núcleo 100% apto para uso comercial y venta como software/plugin:
* **MeshForge Core (`trimesh`, `Pillow`, `NumPy`, `xatlas` opcional):** MIT / BSD.
* **Blender headless (`--background`):** invocado como proceso CLI independiente (sin enlazar GPL).
* **Conector opcional TRELLIS.2 (`comfy_launcher.py`):** MIT vía nodos nativos de ComfyUI.
