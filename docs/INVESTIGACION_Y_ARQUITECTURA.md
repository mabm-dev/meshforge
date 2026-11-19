# Investigación Técnica y Arquitectura — MeshForge

> Base de diseño construida a partir de las pruebas reales en `toreto` (`docs/3D_PIXAL3D_TRELLIS2.md`) y la investigación de estado del arte en pipelines open-source para TRELLIS.2 → Unity / Unreal / Godot.

---

## 1. Diagnóstico del Punto de Partida (lo ya medido en `toreto`)

- **Motor base validado:** TRELLIS.2 (`bf16` y `int8_convrot`) en ComfyUI `0.42.5` con nodos nativos (evitando `nvdiffrast`/`nvdiffrec`).
- **Receta F2 (referencia High-Poly):** `1536`, estructura `32` (12 pasos), forma `30` / subida `20`, remallado `1024 udf + qef + smooth_iters=0`, `1.500.000` caras, texturas `4096`, modelo de difusión en `gpu:1` (RTX 5070 Ti) y decodificación en RTX 5080. Salida: GLB de 80–120 MB.
- **El fallo clave (Prueba U1):**
  - Bajar directamente en un paso a ~8.000 caras con `DecimateMesh (midpoint)` **destruye la geometría** (esquirlas, huecos tapados mal y texturas revueltas).
  - Causa raíz: `midpoint` no minimiza el error cuádrico en aristas duras y un salto de 1.500.000 → 8.000 en un solo colapso borra la silueta arquitectónica.

---

## 2. Hallazgos de Investigación (Web, Foros y Pipelines de Producción 3D)

### A. Por qué falla el decimado simple y cómo lo resuelve la industria
1. **QEM (Quadric Error Metric) con preservación de aristas + multi-etapa:**
   - En arquitectura / *hard-surface* (castillos, muros, armas, props mecánicos), usar `qem` con `line_quadric_weight` (1.0–5.0) y `feature_edge_quadric_weight` (protegiendo ángulos diedros) mantiene las crestas limpias.
   - Hacerlo por etapas (`1.5M → 150k → 30k → objetivo`) evita colapsos catastróficos de triángulos finos.
2. **Separación de estrategias según tipo de asset:**
   - **Arquitectura / Hard-Surface:** QEM con pesos de arista + `Decimate Planar` (colapsar caras coplanares con ángulo < 3°–5° en muros y suelos antes del QEM final).
   - **Orgánico / Personajes / Props esculpidos:** **AutoRemesher** (MIT, quads anisotrópicos con preservación de bordes) o **QuadriFlow** (Blender) para lograr *quads* limpios deformables.
   - **Retopología neuronal (investigación futura):** *MeshAnything V2* para siluetas low-poly estilizadas (revisar licencia y límites de resolución antes de uso comercial).
3. **UV Unwrapping automático de producción:**
   - **`xatlas`** (MIT, bindings Python) genera islas UV sin solapamientos y con *padding* controlado mucho más rápido y estable que el UV por defecto en mallas decimadas.
4. **Baking PBR High-Poly → Low-Poly (la clave visual):**
   - El detalle fino de los 1,5M de caras NO debe vivir en los triángulos del juego: se proyecta mediante **raycasting Selected-to-Active** en **Blender Cycles Headless** (`blender --background --python ...`):
     - **Base Color (Albedo):** transferido desde el High-Poly (con opción de *delighting* suave para reducir sombras horneadas).
     - **Normal Map (Tangent Space):** OpenGL (`+Y`) para Unity/Godot o DirectX (`-Y`) para Unreal Engine.
     - **Ambient Occlusion (AO):** horneado desde la geometría real High-Poly.
     - **Roughness & Metallic:** extraídos vía nodo *Emission* en Cycles para fidelidad exacta sin iluminación.
   - **Empaquetado Unity URP/HDRP Mask Map:** combinar en una sola textura con Pillow (`R = Metallic`, `G = AO`, `B = Detail`, `A = 1 - Roughness (Smoothness)`).

---

## 3. Dos Modos de Operación de MeshForge

### Modo A — Mejora directa sobre cualquier salida de TRELLIS.2 (`refine`)
- Entrada: archivo `.glb` (por ejemplo, cualquier pieza F2 generada en `toreto`).
- Salida: carpeta lista para arrastrar a Unity/Unreal:
  - `asset_lowpoly.fbx` (`-Z` adelante, `+Y` arriba, pivote en el suelo `Y=0`, escala normalizada).
  - `asset_lowpoly.glb` (para inspección inmediata en el visor web).
  - `textures/` (`albedo.png`, `normal.png`, `ao.png`, `roughness.png`, `metallic.png`, `unity_mask_map.png`).
  - `report.json` (caras antes/después, reducción %, peso en MB, cobertura UV, tiempo de proceso).

### Modo B — Lanzador TRELLIS.2 + Mejora Automática (`generate`)
- Envía la imagen al ComfyUI de la torre usando la Receta F2 (o la variante con QEM multi-etapa ya en el grafo).
- Descarga el High-Poly automáticamente y encadena el Modo A sin intervención manual.

---

## 4. Hoja de Ruta (de MVP para tu juego a producto vendible)

- **Fase 1 (Validación con tu juego Unity — Semana 1):**
  - Implementar `refine` con limpieza `trimesh` + pipeline Blender headless (`Decimate Planar` + QEM multi-etapa + `xatlas` + Cycles PBR Bake + Unity Mask Map + FBX/GLB).
  - Probar con 3 piezas reales de `toreto` (fortaleza, puerta, torre) y comparar en `viewer/index.html` y dentro de Unity (`fulgor-medieval-unity`).
- **Fase 2 (Lanzador + Presets + Calidad — Semana 2):**
  - Conectar `comfy_launcher.py` a tu ComfyUI y añadir presets (`unity_architecture`, `unity_prop`, `unity_hero`, `mobile_vr`, `unreal_nanite_clean`).
  - Añadir generación automática de LOD0 / LOD1 / LOD2 y colisión convexa (`UCX_`).
- **Fase 3 (Empaquetado comercial — Si valida en tu juego):**
  - Worker GPU serverless (RunPod / Modal) + Web App con visor interactivo + Stripe por créditos (o plugin directo de Blender/Unity).
