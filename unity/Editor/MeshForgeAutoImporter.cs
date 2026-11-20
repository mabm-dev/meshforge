// Coloca este script en Assets/Editor/MeshForgeAutoImporter.cs dentro de tu proyecto Unity.
// Menu: Tools -> MeshForge -> Build Prefab From Selected Folder
// Monta automaticamente Material (URP/HDRP/Built-in), Normal Map, Mask Map, LODGroup (LOD0/1/2) y MeshCollider.

#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace MeshForge.UnityTools
{
    public static class MeshForgeAutoImporter
    {
        [Serializable]
        private class Manifest
        {
            public string stem;
            public string fbx_lod0;
            public string[] fbx_lods;
            public string collider_fbx;
            public string albedo;
            public string normal;
            public string unity_mask_map;
            public string orm;
        }

        [MenuItem("Tools/MeshForge/Build Prefab From Selected Folder")]
        public static void BuildFromSelection()
        {
            string folder = GetSelectedFolderPath();
            if (string.IsNullOrEmpty(folder))
            {
                EditorUtility.DisplayDialog("MeshForge", "Selecciona en Project la carpeta exportada por MeshForge.", "OK");
                return;
            }

            string manifestFile = Path.Combine(folder, "meshforge_manifest.json");
            if (!File.Exists(manifestFile))
            {
                EditorUtility.DisplayDialog("MeshForge", "No se encontro meshforge_manifest.json en:\n" + folder, "OK");
                return;
            }

            var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestFile));
            ConfigureTextures(folder, manifest);
            Material mat = CreatePbrMaterial(folder, manifest);
            GameObject prefab = CreateLodPrefab(folder, manifest, mat);

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Selection.activeObject = prefab;
            Debug.Log($"[MeshForge] Prefab Game-Ready creado correctamente: {AssetDatabase.GetAssetPath(prefab)}");
        }

        private static string GetSelectedFolderPath()
        {
            if (Selection.activeObject == null) return null;
            string path = AssetDatabase.GetAssetPath(Selection.activeObject);
            if (string.IsNullOrEmpty(path)) return null;
            return Directory.Exists(path) ? path : Path.GetDirectoryName(path);
        }

        private static void ConfigureTextures(string folder, Manifest m)
        {
            ConfigureTex(CombineAsset(folder, m.normal), isNormal: true, srgb: false);
            ConfigureTex(CombineAsset(folder, m.unity_mask_map), isNormal: false, srgb: false);
            ConfigureTex(CombineAsset(folder, m.orm), isNormal: false, srgb: false);
            ConfigureTex(CombineAsset(folder, m.albedo), isNormal: false, srgb: true);
        }

        private static void ConfigureTex(string assetPath, bool isNormal, bool srgb)
        {
            if (string.IsNullOrEmpty(assetPath)) return;
            var importer = AssetImporter.GetAtPath(assetPath) as TextureImporter;
            if (importer == null) return;

            bool dirty = false;
            var expectedType = isNormal ? TextureImporterType.NormalMap : TextureImporterType.Default;
            if (importer.textureType != expectedType)
            {
                importer.textureType = expectedType;
                dirty = true;
            }
            if (!isNormal && importer.sRGBTexture != srgb)
            {
                importer.sRGBTexture = srgb;
                dirty = true;
            }
            if (importer.maxTextureSize < 2048)
            {
                importer.maxTextureSize = 4096;
                dirty = true;
            }
            if (dirty) importer.SaveAndReimport();
        }

        private static Material CreatePbrMaterial(string folder, Manifest m)
        {
            Shader shader = DetectRenderPipelineShader();
            var mat = new Material(shader) { name = m.stem + "_Mat" };

            Texture2D albedo = LoadTex(folder, m.albedo);
            Texture2D normal = LoadTex(folder, m.normal);
            Texture2D mask = LoadTex(folder, m.unity_mask_map);

            if (shader.name.Contains("Universal Render Pipeline"))
            {
                if (albedo) mat.SetTexture("_BaseMap", albedo);
                if (normal) { mat.SetTexture("_BumpMap", normal); mat.EnableKeyword("_NORMALMAP"); }
                if (mask)
                {
                    mat.SetTexture("_MetallicGlossMap", mask);
                    mat.SetTexture("_OcclusionMap", mask);
                    mat.SetFloat("_Smoothness", 1.0f);
                    mat.EnableKeyword("_METALLICSPECGLOSSMAP");
                }
            }
            else if (shader.name.Contains("HDRP"))
            {
                if (albedo) mat.SetTexture("_BaseColorMap", albedo);
                if (normal) { mat.SetTexture("_NormalMap", normal); mat.EnableKeyword("_NORMALMAP"); }
                if (mask) { mat.SetTexture("_MaskMap", mask); mat.EnableKeyword("_MASKMAP"); }
            }
            else
            {
                if (albedo) mat.SetTexture("_MainTex", albedo);
                if (normal) { mat.SetTexture("_BumpMap", normal); mat.EnableKeyword("_NORMALMAP"); }
                if (mask)
                {
                    mat.SetTexture("_MetallicGlossMap", mask);
                    mat.SetTexture("_OcclusionMap", mask);
                    mat.SetFloat("_GlossMapScale", 1.0f);
                    mat.EnableKeyword("_METALLICGLOSSMAP");
                }
            }

            string matPath = Path.Combine(folder, m.stem + "_Mat.mat").Replace("\\", "/");
            AssetDatabase.CreateAsset(mat, matPath);
            return mat;
        }

        private static GameObject CreateLodPrefab(string folder, Manifest m, Material mat)
        {
            var root = new GameObject(m.stem);
            var lodGroup = root.AddComponent<LODGroup>();
            var lodList = new List<LOD>();

            var fbxFiles = new List<string>();
            if (!string.IsNullOrEmpty(m.fbx_lod0)) fbxFiles.Add(m.fbx_lod0);
            if (m.fbx_lods != null) fbxFiles.AddRange(m.fbx_lods);

            float[] thresholds = { 0.45f, 0.18f, 0.04f };
            for (int i = 0; i < fbxFiles.Count; i++)
            {
                string fbxAsset = CombineAsset(folder, fbxFiles[i]);
                var fbxObj = AssetDatabase.LoadAssetAtPath<GameObject>(fbxAsset);
                if (fbxObj == null) continue;

                var inst = (GameObject)PrefabUtility.InstantiatePrefab(fbxObj, root.transform);
                inst.name = $"{m.stem}_LOD{i}";
                var renderers = inst.GetComponentsInChildren<Renderer>();
                foreach (var r in renderers) r.sharedMaterial = mat;

                float screenHeight = i < thresholds.Length ? thresholds[i] : 0.02f;
                lodList.Add(new LOD(screenHeight, renderers));
            }

            if (lodList.Count > 0)
            {
                lodGroup.SetLODs(lodList.ToArray());
                lodGroup.RecalculateBounds();
            }

            // Adjuntar MeshCollider ligero desde _collider.fbx
            if (!string.IsNullOrEmpty(m.collider_fbx))
            {
                string colPath = CombineAsset(folder, m.collider_fbx);
                var colMesh = AssetDatabase.LoadAssetAtPath<Mesh>(colPath);
                if (colMesh != null)
                {
                    var mc = root.AddComponent<MeshCollider>();
                    mc.sharedMesh = colMesh;
                    mc.convex = true;
                }
            }

            string prefabPath = Path.Combine(folder, m.stem + "_GameReady.prefab").Replace("\\", "/");
            GameObject saved = PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            UnityEngine.Object.DestroyImmediate(root);
            return saved;
        }

        private static Shader DetectRenderPipelineShader()
        {
            var rp = GraphicsSettings.currentRenderPipeline;
            if (rp != null)
            {
                string name = rp.GetType().Name;
                if (name.Contains("Universal")) return Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
                if (name.Contains("HD")) return Shader.Find("HDRP/Lit") ?? Shader.Find("Standard");
            }
            return Shader.Find("Standard");
        }

        private static Texture2D LoadTex(string folder, string rel)
        {
            string p = CombineAsset(folder, rel);
            return string.IsNullOrEmpty(p) ? null : AssetDatabase.LoadAssetAtPath<Texture2D>(p);
        }

        private static string CombineAsset(string folder, string rel)
        {
            if (string.IsNullOrEmpty(rel)) return null;
            return Path.Combine(folder, rel).Replace("\\", "/");
        }
    }
}
#endif
