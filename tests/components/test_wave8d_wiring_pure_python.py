"""Pure-Python structural & fallback verification for Wave 8D recipe wiring.

Runs locally without PyTorch or CUDA via ``python3 -m unittest``.
"""

from __future__ import annotations

import ast
import pathlib
import unittest


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MHC_OVERLAP = _REPO_ROOT / "hyperflare_recipes" / "components" / "mhc_overlap.py"
_DECODER = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
_DSPARK = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dspark.py"
_ATTENTION = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"
_WEIGHTS = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "weights.py"


class TestWave8DRecipeWiringStatic(unittest.TestCase):
    def test_mhc_overlap_exports_fused_and_m128_helpers(self):
        tree = ast.parse(_MHC_OVERLAP.read_text())
        top_defs = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }
        expected = {
            "_cluster_size_for_tokens",
            "_fn_sinkhorn_bucket",
            "_compile_fn_sinkhorn",
            "supports_fused_mhc_allreduce",
            "pack_mxfp8_scale_mma",
            "SplitLaggedMHC",
            "PreparedFusedMhcAllReducePostYNorm",
            "link_fused_mhc_layers",
        }
        missing = expected - top_defs
        self.assertEqual(missing, set(), f"Missing symbols in mhc_overlap.py: {missing}")

        # Verify supports_fused_mhc_allreduce allows HIER4X2_AR_MHC_MAX_TOKENS (> 32).
        src = _MHC_OVERLAP.read_text()
        self.assertIn("HIER4X2_AR_MHC_MAX_TOKENS", src)
        self.assertIn("CLUSTER_AR_MHC_MAX_TOKENS", src)

    def test_decoder_and_dspark_link_fused_mhc_layers(self):
        dec_src = _DECODER.read_text()
        dsp_src = _DSPARK.read_text()
        for sym in (
            "PreparedFusedMhcAllReducePostYNorm",
            "attn_fused_mhc",
            "ffn_fused_mhc",
            "defer_mlp_reduce",
            "fused_mhc_runtime",
            "_link_fused_mhc_layers(self.layers)",
            'getattr(self.shared, "supports_residual", False)',
        ):
            self.assertIn(sym, dec_src, f"Expected {sym!r} in decoder.py")
        self.assertIn("_link_fused_mhc_layers(self.layers)", dsp_src)

    def test_attention_and_weights_guard_optional_dense_epilogues(self):
        attn_src = _ATTENTION.read_text()
        wts_src = _WEIGHTS.read_text()
        # Both must wrap dense_epilogues import in try/except ImportError so
        # wt-hr-w8d works standalone before dense_epilogues lands.
        for path, src in ((_ATTENTION, attn_src), (_WEIGHTS, wts_src)):
            tree = ast.parse(src)
            found_guarded = False
            for node in tree.body:
                if isinstance(node, ast.Try):
                    seg = ast.get_source_segment(src, node) or ""
                    if "dense_epilogues" in seg and "ImportError" in seg:
                        found_guarded = True
                        break
            self.assertTrue(
                found_guarded,
                f"{path.name} must guard dense_epilogues import with try/except ImportError",
            )
        self.assertIn("_project_q_b_with_rope", attn_src)
        self.assertIn("_project_index_q_with_rope", attn_src)
        self.assertIn("q_b_dense_rope", attn_src)
        self.assertIn("index_query_dense_rope", attn_src)
        self.assertIn("inspect.signature(self.load_linear_group)", wts_src)
        self.assertIn("k_alignment=64", wts_src)


if __name__ == "__main__":
    unittest.main()
