# Estado de MeshForge, pendientes y mejoras previstas

Última actualización: 2026-12-05 (base `main` en `479bb37`).

---

## 1. Lo que ya funciona y está validado

### En `mabm-dev/meshforge` (`main` @ `479bb37`)
- **Preset `fulgor_edificio_40k`** (PR #5, fusionado): flujo específico de edificios de Fulgor Medieval en dos fases (`edificio_40k.py` + `blender_edificio_40k.py`):
  - Fase 1 (`vistas`): TRELLIS.2 perfil H3 (`700k` tris, textura 4K) + 4 renders ortográficos (`-Y`, `+X`, `+Y`, `-X`) y `edificio_estado.json` atómico (`fase = "elegir_puerta"`).
  - Fase 2 (`terminar_edificio`): intermedia `100k` por remallado de vóxeles (`4 mm`) y suavizado `2`, UV por agrupación de caras, bake en GPU y reducción con `gltfpack` (`meshoptimizer -se 0.05`) a `40k` + `Weighted Normal`. Evita los destrozos de `Decimate` en tejados, aleros y ventanas.
- **Preset `fulgor_edificio` (12k)** (PR #3, fusionado):
  - Presupuesto automático hasta `12.000` tris, texturas `2048 px`, solo `LOD0` y `LOD1`, sin colisionador ni `UV2`.
  - Oclusión aparte en escala de grises lineal (`L`, 1 canal) en `textures/<stem>_ao.png` (misma resolución y UV que el Albedo), enlazada en `meshforge_manifest.json` (`"ao"`) para `_OcclusionMap`.
  - Orientación del modelo intacta (`normalize_transform` no rota, cubierto por test).
- **Control de silueta en LODs** (`presupuesto.py`, `blender_worker.py`):
  - Medición en las dos direcciones (`Low->High` y `High->Low`), respaldo desde malla alta y descarte automático si un nivel no ahorra al menos un `40 %` respecto al anterior.
- **Horneado de normales y `xatlas` remoto**:
  - `remote_runner.py` propaga `MESHFORGE_BLENDER_DEPS` (`D:\IA\meshforge\deps_blender`) para usar `xatlas` en remoto.
  - Normal Map sin maquillar: fondo neutro tangente `(0.5, 0.5, 1.0)`, `samples = 1`, margen `4 px` (`ADJACENT_FACES`) y extrusión ajustada (`~6 mm`). Validado en crudo: `Z+ 95,3 %` / `unit 95,4 %` en la torre de vigilancia (`QA 97 S`), y `Z+ 99,1 %` / `unit 99,1 %` en `3D-254` (`QA 100 S`).
  - Relleno de píxeles sin impacto en Albedo (`albedo_inpaint`) con conteo registrado en `report.json`.

### En la torre (BigPC) y panel de Toreto
- `D:\IA\meshforge` actualizado a `256da8d` (backup previo en `D:\IA\meshforge_bak_2026-11-21`, `deps` y `deps_blender` intactos).
- Panel de Toreto (`mabm-dev/toreto` PR #79 fusionado y desplegado en `ct-claude`): botón «Optimizar 3D» incluye `Edificio Fulgor · 12k tris · 2K, solo LOD0 y LOD1` (`fulgor_edificio`). Probado de punta a punta en `https://toreto.tail461237.ts.net/panel` (`3D-304`: `7.799` tris LOD0, `3.899` tris LOD1, sin LOD2, sin colisionador, sin UV2, AO gris `L` 2048×2048, `QA 100 S`).

---

## 2. Pendiente inmediato

1. **Decidir sobre la PR #4 (`fix/plan-b-laminas-y-qa`, abierta en GitHub):**
   - Endurece el Quality Gate (`qa.py`) para suspender (`score < 60`, `passed = False`) cuando `High->Low p99 > 1,0 %` o `albedo_inpaint.filled_pct > 2,0 %`.
   - Añade al Plan B un voxel más grueso con suavizado + `SHRINKWRAP` (y respaldo `DECIMATE` sobre la malla atascada) cuando el voxel fino perfora láminas finas (en `ed_vivienda_sencilla_00001.glb` bajó `High->Low p99` de `1,62 %` a `0,85 %`, dejando el LOD0 entero y sin regresiones en la torre `97 S`).
   - Valorar si fusionar PR #4 completa (sigue siendo útil para `unity_architecture`, `unity_prop` y `fulgor_edificio` 12k) o extraer solo la parte de `qa.py`.
2. **Actualizar `D:\IA\meshforge` en BigPC con `479bb37` (PR #5):**
   - La torre sigue en `256da8d`, por lo que todavía no tiene `fulgor_edificio_40k` desplegado.
   - Antes de actualizar: hacer backup fechado (sin tocar `deps` ni `deps_blender`) y comprobar que `D:\IA\gltfpack\gltfpack.exe` está presente.
3. **Integrar `fulgor_edificio_40k` en el panel de Toreto (si se va a lanzar desde web):**
   - Requiere soportar el paso intermedio de selección de puerta (`fase = "elegir_puerta"` con las 4 vistas) en el panel/API de Toreto.
4. **Revisar en Unity los edificios reales:**
   - Valorar en el juego si el triángulo oscuro residual en la esquina inferior derecha del estandarte de la torre (`fulgor_edificio` 12k, pliegue del remallado por vóxeles en lámina fina) se nota a distancia de mapa, o si los edificios pasan directamente a `fulgor_edificio_40k`.

---

## 3. Mejoras identificadas (sin implementar todavía)

- **Evitar estiramiento de textura en LODs desde `base_alta`:**
  - En la vivienda sencilla (`fulgor_edificio` 12k), `LOD1` salió desde `base_alta` con `DATA_TRANSFER` de UV por cercanía, lo que estira la textura en triángulos que cruzan costuras UV.
  - Mejora futura: o bien re-proyectar/hornear si se usa `base_alta`, o reducir solo con `meshoptimizer` (`gltfpack -si` con bloqueo de costuras UV) también para LOD1/LOD2 en lugar de `DECIMATE` + `DATA_TRANSFER`.
- **Soporte remoto SSH para `fulgor_edificio_40k`:**
  - Actualmente `edificio_40k.py` asume ejecución local en la torre (`_localizar_blender` y `D:\IA\gltfpack\gltfpack.exe`). Añadir soporte `--runner ssh` (o aviso claro si se invoca con `--runner ssh`) evitaría fallos al lanzarlo desde el portátil.
- **Unificar o aclarar los dos presets de Fulgor (`fulgor_edificio` vs `fulgor_edificio_40k`):**
  - Definir si `fulgor_edificio` (12k, 2K, LOD0+LOD1, AO aparte) se mantiene para edificios secundarios/ligeros o se marca como heredado frente a `fulgor_edificio_40k` (40k, 4K, solo LOD0, sin AO aparte).
  - Si `Fulgor/Terreno` necesita `_OcclusionMap` en `40k`, añadir también la exportación de `T_<Nombre>_AO.png` en escala de grises lineal (`L`) al flujo de `edificio_40k.py`.
- **Métricas básicas de control en `fulgor_edificio_40k`:**
  - Hoy deja `qa.score = None` ("lo visual lo valida Miguel"). Añadir al menos métricas informativas (desviación `High->Low p99` y estadísticas crudas del Normal Map) sin bloquear la exportación ayudaría a detectar regresiones al procesar lotes de edificios.
- **Calibración del umbral de `albedo_inpaint`:**
  - En `ed_vivienda_sencilla_00001.glb`, el umbral `rgb.max < 0.012` marcó un `11,48 %` de píxeles (incluyendo zonas muy oscuras como ventanas interiores). Detectar píxeles sin impacto con un canal alfa o color centinela en lugar de umbral de brillo evitaría falsos positivos en materiales negros reales.
- **Tests portables (`pytest` opcional):**
  - `tests/test_edificio_40k.py` importa `pytest`, mientras que `test_meshforge.py` y `test_presupuesto.py` corren sin él. Añadir `pytest` a extras de desarrollo en `pyproject.toml` (o usar `unittest`) para que toda la suite sea reproducible en cualquier entorno.
