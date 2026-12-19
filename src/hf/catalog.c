#include "catalog.h"

#include <stddef.h>

#define COUNT(array) ((int)(sizeof(array) / sizeof((array)[0])))
#define VARIANT(name, files) {name, files, COUNT(files), NULL, NULL}
#define DISABLED(name) {name, NULL, 0, NULL, NULL}

/* Revisions and LFS object SHA-256 digests come from the pinned Hub trees.
 * Downloadable variants follow the compatibility survey in docs/HF_DOWNLOAD_PLAN.md.
 * Disabled names describe the other primary GGUF variants at those revisions. */

static const hf_file_spec lfm3_vl_qad_q4_0[] = {
    {"LFM3-VL-2B-QAD-Q4_0.gguf", UINT64_C(1049615648),
     "621c455376cb96a20891697deb9975c6fb47dd5ea98ed3ad1f3b7e8f24f0b1e6"},
};
static const hf_file_spec lfm3_vl_q4_k_m[] = {
    {"LFM3-VL-2B-Q4_K_M.gguf", UINT64_C(1099627808),
     "56dac2e192ff0d9ab8507f4f1aeb4aed0463449bbbefaac79497f041c95f21eb"},
};
static const hf_file_spec lfm3_vl_q8_0[] = {
    {"LFM3-VL-2B-Q8_0.gguf", UINT64_C(1846238496),
     "e138e54189a751d90ea8c0b236360490613ecd465d28d68fa6094d3db7fa6727"},
};
static const hf_variant lfm3_vl_variants[] = {
    VARIANT("QAD-Q4_0", lfm3_vl_qad_q4_0),
    VARIANT("Q4_K_M", lfm3_vl_q4_k_m),
    VARIANT("Q8_0", lfm3_vl_q8_0),
    DISABLED("BF16"),
    DISABLED("F16"),
    DISABLED("NVFP4"),
    DISABLED("Q5_K_M"),
    DISABLED("Q6_K"),
};
static const hf_extra lfm3_vl_extras[] = {
    {"Vision projector", "vision", 0,
     {"mmproj-LFM3-VL-2B-Q8_0.gguf", UINT64_C(203031872),
      "c5c5b58d544a18da919172d2d0368090ea1a4a351b6feb7f8a326a264a5918ab"}},
};

static const hf_file_spec lfm3_qad_q4_0[] = {
    {"LFM3-1.7B-QAD-Q4_0.gguf", UINT64_C(1049615680),
     "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"},
};
static const hf_variant lfm3_variants[] = {
    VARIANT("QAD-Q4_0", lfm3_qad_q4_0),
    DISABLED("BF16"),
    DISABLED("F16"),
    DISABLED("NVFP4"),
    DISABLED("Q4_K_M"),
    DISABLED("Q5_K_M"),
    DISABLED("Q6_K"),
    DISABLED("Q8_0"),
};

static const hf_file_spec gemma_ud_q4_k_xl[] = {
    {"gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", UINT64_C(6716356800),
     "90fd44e29e0d7cffeb0fd00dc73cfdab9ed0b0e95306ecf7821ea634c940c370"},
};
static const hf_variant gemma_variants[] = {
    VARIANT("UD-Q4_K_XL", gemma_ud_q4_k_xl),
};
static const hf_extra gemma_extras[] = {
    {"MTP drafter", "mtp", 0,
     {"mtp-gemma-4-12B-it.gguf", UINT64_C(253708800),
      "fcb35dea42c71333db904cee11baac525c9ef872818ee3753f6cb156f3c6f4f6"}},
};

static const hf_file_spec qwen35_q4_0[] = {
    {"Qwen3.5-9B-Q4_0.gguf", UINT64_C(5551599968),
     "1b69b7e765387778195c044b5aa1db9c5232568f9dbdc4704b940f612b7d7498"},
};
static const hf_variant qwen35_variants[] = {
    VARIANT("Q4_0", qwen35_q4_0),
    DISABLED("BF16"),
    DISABLED("IQ4_NL"),
    DISABLED("IQ4_XS"),
    DISABLED("Q3_K_M"),
    DISABLED("Q3_K_S"),
    DISABLED("Q4_1"),
    DISABLED("Q4_K_M"),
    DISABLED("Q4_K_S"),
    DISABLED("Q5_K_M"),
    DISABLED("Q5_K_S"),
    DISABLED("Q6_K"),
    DISABLED("Q8_0"),
    DISABLED("UD-IQ2_M"),
    DISABLED("UD-IQ3_XXS"),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    DISABLED("UD-Q4_K_XL"),
    DISABLED("UD-Q5_K_XL"),
    DISABLED("UD-Q6_K_XL"),
    DISABLED("UD-Q8_K_XL"),
};
static const hf_extra qwen35_extras[] = {
    {"Vision projector", "vision", 0,
     {"mmproj-F16.gguf", UINT64_C(918165984),
      "5a40d1f771686432172a4981018a0d30d03a5aaf5793a5badd5416573362a232"}},
};

static const hf_file_spec inkling_unsloth_ud_q4_k_xl[] = {
    {"Inkling-2-Mini-UD-Q4_K_XL.gguf", UINT64_C(17629760736),
     "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"},
};
static const hf_variant inkling_unsloth_variants[] = {
    VARIANT("UD-Q4_K_XL", inkling_unsloth_ud_q4_k_xl),
    DISABLED("UD-IQ1_M"),
    DISABLED("UD-IQ1_S"),
    DISABLED("UD-IQ2_XXS"),
    DISABLED("UD-IQ3_XXS"),
    DISABLED("UD-IQ4_XS"),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    DISABLED("UD-Q4_K_M"),
    DISABLED("UD-Q8_K_XL"),
};
static const hf_extra inkling_unsloth_extras[] = {
    {"DSpark drafter", "dspark", 0,
     {"dspark-Inkling-2-Mini-Q8_0.gguf", UINT64_C(503889952),
      "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"}},
};

static const hf_file_spec inkling_ggml_iq4_nl[] = {
    {"Inkling-2-Mini-IQ4_NL.gguf", UINT64_C(17627940768),
     "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"},
};
static const hf_variant inkling_ggml_variants[] = {
    VARIANT("IQ4_NL", inkling_ggml_iq4_nl),
    DISABLED("BF16"),
    DISABLED("NVFP4"),
    DISABLED("Q8_0"),
};

static const hf_file_spec ocr_q8_0[] = {
    {"LightOnOCR-3-4B.Q8_0.gguf", UINT64_C(4482403264),
     "eb9f84e81a27f1449bd1fc91eb9b9f7eeeec49bd03483af0423839bc1bf5ffd4"},
};
static const hf_variant ocr_variants[] = {
    VARIANT("Q8_0", ocr_q8_0),
    DISABLED("BF16"),
    DISABLED("Q3_K_L"),
    DISABLED("Q3_K_M"),
    DISABLED("Q4_K_M"),
    DISABLED("Q4_K_S"),
    DISABLED("Q5_K_M"),
    DISABLED("Q5_K_S"),
    DISABLED("Q6_K"),
};
static const hf_extra ocr_extras[] = {
    {"Vision projector", "vision", 1,
     {"LightOnOCR-3-4B.mmproj-q8_0.gguf", UINT64_C(366894656),
      "fd5acde1a7a7439b3f9a720d3cead67378beeaabbecc57fe4b30a7f9b301b102"}},
};

/* The first shard changed between revisions. Keep both complete sets identifiable. */
#define QWEN4_IQ4_XS(first_sha) \
    {"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", UINT64_C(20516282464), first_sha}, \
    {"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", UINT64_C(11520258240), \
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"}
static const hf_file_spec qwen4_ud_iq4_xs[] = {
    QWEN4_IQ4_XS("9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
};
static const hf_file_spec qwen4_previous[] = {
    QWEN4_IQ4_XS("513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
};
#undef QWEN4_IQ4_XS
static const hf_variant qwen4_variants[] = {
    {"UD-IQ4_XS", qwen4_ud_iq4_xs, COUNT(qwen4_ud_iq4_xs),
     "85a51187d937d87d799be9a10fa30732ee31432c", qwen4_previous},
    DISABLED("BF16"),
    DISABLED("Q8_0"),
    DISABLED("UD-IQ1_M"),
    DISABLED("UD-IQ1_S"),
    DISABLED("UD-IQ2_M"),
    DISABLED("UD-IQ2_S"),
    DISABLED("UD-IQ2_XS"),
    DISABLED("UD-IQ2_XXS"),
    DISABLED("UD-IQ3_S"),
    DISABLED("UD-IQ3_XXS"),
    DISABLED("UD-IQ4_NL"),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    DISABLED("UD-Q4_K_M"),
    DISABLED("UD-Q4_K_S"),
    DISABLED("UD-Q4_K_XL"),
    DISABLED("UD-Q5_K_M"),
    DISABLED("UD-Q5_K_S"),
    DISABLED("UD-Q5_K_XL"),
    DISABLED("UD-Q6_K"),
    DISABLED("UD-Q6_K_XL"),
    DISABLED("UD-Q8_K_XL"),
};

static const hf_file_spec bonsai_ptq1_0_mtp[] = {
    {"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", UINT64_C(6232818944),
     "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"},
};
static const hf_variant bonsai_variants[] = {
    VARIANT("PTQ1_0-mtp", bonsai_ptq1_0_mtp),
    DISABLED("PQ2_0"),
    DISABLED("PQ2_0-mtp"),
    DISABLED("PTQ1_0"),
    DISABLED("Q2_0"),
    DISABLED("Q2_0-mtp"),
};

const hf_model_entry hf_catalog[] = {
    {"LFM3-VL 2B", "LiquidAI/LFM3-VL-2B-GGUF",
     "1add221a5ea6c047fcf1eaaf2d247939d7cf8849",
     lfm3_vl_variants, COUNT(lfm3_vl_variants), lfm3_vl_extras, COUNT(lfm3_vl_extras)},
    {"LFM3 1.7B", "LiquidAI/LFM3-1.7B-GGUF",
     "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
     lfm3_variants, COUNT(lfm3_variants), NULL, 0},
    {"Gemma 4 12B IT QAT", "unsloth/gemma-4-12B-it-qat-GGUF",
     "980b060c40a8539ac159e0501a3e0f66a6365af3",
     gemma_variants, COUNT(gemma_variants), gemma_extras, COUNT(gemma_extras)},
    {"Qwen3.5 9B MTP", "unsloth/Qwen3.5-9B-MTP-GGUF",
     "9716a636ee4bddc3fed678220b7a33dd2a4160ae",
     qwen35_variants, COUNT(qwen35_variants), qwen35_extras, COUNT(qwen35_extras)},
    {"Inkling 2 Mini", "unsloth/Inkling-2-Mini-GGUF",
     "8078d149286eec7193795413b9e0643da6d11fa1",
     inkling_unsloth_variants, COUNT(inkling_unsloth_variants), inkling_unsloth_extras, COUNT(inkling_unsloth_extras)},
    {"Inkling 2 Mini", "ggml-org/Inkling-2-Mini-GGUF",
     "0bdc580634ceac4c4d921f452777bf44228de9af",
     inkling_ggml_variants, COUNT(inkling_ggml_variants), NULL, 0},
    {"LightOnOCR 3 4B", "prithivMLmods/LightOnOCR-3-4B-GGUF",
     "8a5f9c3f8687860e052bf30efa043e33ea1ebcb7",
     ocr_variants, COUNT(ocr_variants), ocr_extras, COUNT(ocr_extras)},
    {"Qwen4 35B A3B", "unsloth/Qwen4-35B-A3B-GGUF",
     "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
     qwen4_variants, COUNT(qwen4_variants), NULL, 0},
    {"Ternary Bonsai 2.5 27B", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
     "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
     bonsai_variants, COUNT(bonsai_variants), NULL, 0},
};

const int hf_catalog_count = COUNT(hf_catalog);
