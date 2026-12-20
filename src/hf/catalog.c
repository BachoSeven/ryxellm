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
static const hf_file_spec lfm3_vl_nvfp4[] = {
    {"LFM3-VL-2B-NVFP4.gguf", UINT64_C(1280020064),
     "6101000cf8311ade517f4786ee906dd44f1b9834ebee6acaf37c34c264d4101c"},
};
static const hf_file_spec lfm3_vl_q5_k_m[] = {
    {"LFM3-VL-2B-Q5_K_M.gguf", UINT64_C(1258663200),
     "613496a9437bc72b09f57cb54365a9759dd639e20ce7715470bdd7ac1cf22790"},
};
static const hf_file_spec lfm3_vl_q6_k[] = {
    {"LFM3-VL-2B-Q6_K.gguf", UINT64_C(1427638304),
     "ca44f8ccafd906c359d603b74689c50a939ea099b4f414e7ab86c02dd36c2769"},
};
static const hf_variant lfm3_vl_variants[] = {
    VARIANT("QAD-Q4_0", lfm3_vl_qad_q4_0),
    VARIANT("Q4_K_M", lfm3_vl_q4_k_m),
    VARIANT("Q8_0", lfm3_vl_q8_0),
    DISABLED("BF16"),
    DISABLED("F16"),
    VARIANT("NVFP4", lfm3_vl_nvfp4),
    VARIANT("Q5_K_M", lfm3_vl_q5_k_m),
    VARIANT("Q6_K", lfm3_vl_q6_k),};
static const hf_extra lfm3_vl_extras[] = {
    {"Vision projector", "vision", 0,
     {"mmproj-LFM3-VL-2B-Q8_0.gguf", UINT64_C(203031872),
      "c5c5b58d544a18da919172d2d0368090ea1a4a351b6feb7f8a326a264a5918ab"}},
};

static const hf_file_spec lfm3_qad_q4_0[] = {
    {"LFM3-1.7B-QAD-Q4_0.gguf", UINT64_C(1049615680),
     "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"},
};
static const hf_file_spec lfm3_nvfp4[] = {
    {"LFM3-1.7B-NVFP4.gguf", UINT64_C(1280019776),
     "462c2379586a45b30fe3dbfa30e6ff08cbb440734d6934689e24e4fe59a67bec"},
};
static const hf_file_spec lfm3_q4_k_m[] = {
    {"LFM3-1.7B-Q4_K_M.gguf", UINT64_C(1099627808),
     "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"},
};
static const hf_file_spec lfm3_q5_k_m[] = {
    {"LFM3-1.7B-Q5_K_M.gguf", UINT64_C(1258663200),
     "41e51fb0be5f472d323055f2734d986d5a2429570973508fa6322f3f07f6d7f3"},
};
static const hf_file_spec lfm3_q6_k[] = {
    {"LFM3-1.7B-Q6_K.gguf", UINT64_C(1427638304),
     "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"},
};
static const hf_file_spec lfm3_q8_0[] = {
    {"LFM3-1.7B-Q8_0.gguf", UINT64_C(1846238496),
     "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"},
};
static const hf_variant lfm3_variants[] = {
    VARIANT("QAD-Q4_0", lfm3_qad_q4_0),
    DISABLED("BF16"),
    DISABLED("F16"),
    VARIANT("NVFP4", lfm3_nvfp4),
    VARIANT("Q4_K_M", lfm3_q4_k_m),
    VARIANT("Q5_K_M", lfm3_q5_k_m),
    VARIANT("Q6_K", lfm3_q6_k),
    VARIANT("Q8_0", lfm3_q8_0),};

static const hf_file_spec gemma_ud_q4_k_xl[] = {
    {"gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", UINT64_C(6716356800),
     "90fd44e29e0d7cffeb0fd00dc73cfdab9ed0b0e95306ecf7821ea634c940c370"},
};
static const hf_variant gemma_variants[] = {
    VARIANT("UD-Q4_K_XL", gemma_ud_q4_k_xl),};
static const hf_extra gemma_extras[] = {
    {"MTP drafter", "mtp", 0,
     {"mtp-gemma-4-12B-it.gguf", UINT64_C(253708800),
      "fcb35dea42c71333db904cee11baac525c9ef872818ee3753f6cb156f3c6f4f6"}},
};

static const hf_file_spec qwen35_q4_0[] = {
    {"Qwen3.5-9B-Q4_0.gguf", UINT64_C(5551599968),
     "1b69b7e765387778195c044b5aa1db9c5232568f9dbdc4704b940f612b7d7498"},
};
static const hf_file_spec qwen35_iq4_nl[] = {
    {"Qwen3.5-9B-IQ4_NL.gguf", UINT64_C(5644398944),
     "3ec0b8bfbcda213fba4440ed5be1d9f790e7065b4e56603acdac63407e1a75db"},
};
static const hf_file_spec qwen35_iq4_xs[] = {
    {"Qwen3.5-9B-IQ4_XS.gguf", UINT64_C(5467189600),
     "ae12dbb111cf96bc990742f320b05f229a31785920e1b16ae376ae3394f94222"},
};
static const hf_file_spec qwen35_q4_1[] = {
    {"Qwen3.5-9B-Q4_1.gguf", UINT64_C(6022541664),
     "2745a6bb0e765ae011a4ed6c550e6a384dd8f8de8d10d634c46de7986a3131d5"},
};
static const hf_file_spec qwen35_q4_k_m[] = {
    {"Qwen3.5-9B-Q4_K_M.gguf", UINT64_C(5868826976),
     "e8dd94817e95d6c0939102049d068418269978377b13616c4726235e232841fe"},
};
static const hf_file_spec qwen35_q4_k_s[] = {
    {"Qwen3.5-9B-Q4_K_S.gguf", UINT64_C(5577290080),
     "8870a76668f73457fc109e1564d0ba9ed7b3fc23e552227ee062618831f9c9d2"},
};
static const hf_file_spec qwen35_q5_k_m[] = {
    {"Qwen3.5-9B-Q5_K_M.gguf", UINT64_C(6729445728),
     "1732d6616554b102be9bc41684cd094f471e1b3067f5e5a89eb5a86a5a4f2a6c"},
};
static const hf_file_spec qwen35_q5_k_s[] = {
    {"Qwen3.5-9B-Q5_K_S.gguf", UINT64_C(6559543648),
     "66c27453c72c84bc7eebfcd7743a4fbd341344ba99776347231152b34abbe8a5"},
};
static const hf_file_spec qwen35_q6_k[] = {
    {"Qwen3.5-9B-Q6_K.gguf", UINT64_C(7684551008),
     "8ae8fd04e30c5a4af3ef72654729fb0d7f33615cac1ba335dd88084a56287934"},
};
static const hf_file_spec qwen35_q8_0[] = {
    {"Qwen3.5-9B-Q8_0.gguf", UINT64_C(9786061152),
     "107125cda29dc42d62f5ba8ffac8817d21a9d7bd06c1b35860491a00a170ad4e"},
};
static const hf_file_spec qwen35_ud_q4_k_xl[] = {
    {"Qwen3.5-9B-UD-Q4_K_XL.gguf", UINT64_C(6135034208),
     "362f85a2d7dbc0259e926d5ac33ca0d0f17fd3753496d65bfd2106384c929d3f"},
};
static const hf_file_spec qwen35_ud_q5_k_xl[] = {
    {"Qwen3.5-9B-UD-Q5_K_XL.gguf", UINT64_C(6874345824),
     "bb0aa4bf2acf4b6d97eca051a7af91200729e9e97449ce98785af9e70f6d703c"},
};
static const hf_variant qwen35_variants[] = {
    VARIANT("Q4_0", qwen35_q4_0),
    DISABLED("BF16"),
    VARIANT("IQ4_NL", qwen35_iq4_nl),
    VARIANT("IQ4_XS", qwen35_iq4_xs),
    DISABLED("Q3_K_M"),
    DISABLED("Q3_K_S"),
    VARIANT("Q4_1", qwen35_q4_1),
    VARIANT("Q4_K_M", qwen35_q4_k_m),
    VARIANT("Q4_K_S", qwen35_q4_k_s),
    VARIANT("Q5_K_M", qwen35_q5_k_m),
    VARIANT("Q5_K_S", qwen35_q5_k_s),
    VARIANT("Q6_K", qwen35_q6_k),
    VARIANT("Q8_0", qwen35_q8_0),
    DISABLED("UD-IQ2_M"),
    DISABLED("UD-IQ3_XXS"),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    VARIANT("UD-Q4_K_XL", qwen35_ud_q4_k_xl),
    VARIANT("UD-Q5_K_XL", qwen35_ud_q5_k_xl),
    DISABLED("UD-Q6_K_XL"),
    DISABLED("UD-Q8_K_XL"),};
static const hf_extra qwen35_extras[] = {
    {"Vision projector", "vision", 0,
     {"mmproj-F16.gguf", UINT64_C(918165984),
      "5a40d1f771686432172a4981018a0d30d03a5aaf5793a5badd5416573362a232"}},
};

static const hf_file_spec inkling_unsloth_ud_q4_k_xl[] = {
    {"Inkling-2-Mini-UD-Q4_K_XL.gguf", UINT64_C(17629760736),
     "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"},
};
static const hf_file_spec inkling_unsloth_ud_iq4_xs[] = {
    {"Inkling-2-Mini-UD-IQ4_XS.gguf", UINT64_C(15733756512),
     "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"},
};
static const hf_file_spec inkling_unsloth_ud_q4_k_m[] = {
    {"Inkling-2-Mini-UD-Q4_K_M.gguf", UINT64_C(16610544608),
     "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"},
};
static const hf_variant inkling_unsloth_variants[] = {
    VARIANT("UD-Q4_K_XL", inkling_unsloth_ud_q4_k_xl),
    DISABLED("UD-IQ1_M"),
    DISABLED("UD-IQ1_S"),
    DISABLED("UD-IQ2_XXS"),
    DISABLED("UD-IQ3_XXS"),
    VARIANT("UD-IQ4_XS", inkling_unsloth_ud_iq4_xs),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    VARIANT("UD-Q4_K_M", inkling_unsloth_ud_q4_k_m),
    DISABLED("UD-Q8_K_XL"),};
static const hf_extra inkling_unsloth_extras[] = {
    {"DSpark drafter", "dspark", 0,
     {"dspark-Inkling-2-Mini-Q8_0.gguf", UINT64_C(503889952),
      "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"}},
};

static const hf_file_spec inkling_ggml_iq4_nl[] = {
    {"Inkling-2-Mini-IQ4_NL.gguf", UINT64_C(17627940768),
     "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"},
};
static const hf_file_spec inkling_ggml_nvfp4[] = {
    {"Inkling-2-Mini-NVFP4.gguf", UINT64_C(17627963488),
     "d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37"},
};
static const hf_file_spec inkling_ggml_q8_0[] = {
    {"Inkling-2-Mini-Q8_0.gguf", UINT64_C(27820099264),
     "d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da"},
};
static const hf_variant inkling_ggml_variants[] = {
    VARIANT("IQ4_NL", inkling_ggml_iq4_nl),
    DISABLED("BF16"),
    VARIANT("NVFP4", inkling_ggml_nvfp4),
    VARIANT("Q8_0", inkling_ggml_q8_0),};

static const hf_file_spec ocr_q8_0[] = {
    {"LightOnOCR-3-4B.Q8_0.gguf", UINT64_C(4482403264),
     "eb9f84e81a27f1449bd1fc91eb9b9f7eeeec49bd03483af0423839bc1bf5ffd4"},
};
static const hf_file_spec ocr_q4_k_m[] = {
    {"LightOnOCR-3-4B.Q4_K_M.gguf", UINT64_C(2708804544),
     "65a9f78fd67102aeffa98790b3e3eeb33855ded764f94d1cdb42fd0532dda497"},
};
static const hf_file_spec ocr_q4_k_s[] = {
    {"LightOnOCR-3-4B.Q4_K_S.gguf", UINT64_C(2563888064),
     "844950b0028864e5c0aaea8ad2dd42bb733183905cb2e152391b2807da079827"},
};
static const hf_file_spec ocr_q5_k_m[] = {
    {"LightOnOCR-3-4B.Q5_K_M.gguf", UINT64_C(3074986944),
     "f10b1f3cd624352479c17fe7507bf9cb1370a913133855cdb93cd2b965914680"},
};
static const hf_file_spec ocr_q5_k_s[] = {
    {"LightOnOCR-3-4B.Q5_K_S.gguf", UINT64_C(2990035904),
     "0261f8b6550073a90057503883c1cc70be87eafa2a0f2de9fcefd8060e3fe447"},
};
static const hf_file_spec ocr_q6_k[] = {
    {"LightOnOCR-3-4B.Q6_K.gguf", UINT64_C(3464055744),
     "16fde19fbcc951561378746b3e6d57b32805a9ff300f80d5baff675cffa52b7c"},
};
static const hf_variant ocr_variants[] = {
    VARIANT("Q8_0", ocr_q8_0),
    DISABLED("BF16"),
    DISABLED("Q3_K_L"),
    DISABLED("Q3_K_M"),
    VARIANT("Q4_K_M", ocr_q4_k_m),
    VARIANT("Q4_K_S", ocr_q4_k_s),
    VARIANT("Q5_K_M", ocr_q5_k_m),
    VARIANT("Q5_K_S", ocr_q5_k_s),
    VARIANT("Q6_K", ocr_q6_k),};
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
static const hf_file_spec qwen4_q8_0[] = {
    {"Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", UINT64_C(38232743776),
     "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"},
    {"Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", UINT64_C(21760487616),
     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"},
};
static const hf_file_spec qwen4_ud_iq4_nl[] = {
    {"UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf", UINT64_C(21581766752),
     "4bf992f33edca0846495fd2ca4cf2ebd1bebca039447bebeb0d990d816b6d119"},
    {"UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf", UINT64_C(11520258240),
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
};
static const hf_file_spec qwen4_ud_q4_k_m[] = {
    {"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", UINT64_C(23664328800),
     "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"},
    {"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", UINT64_C(11520258240),
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
};
static const hf_file_spec qwen4_ud_q4_k_s[] = {
    {"UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf", UINT64_C(22655508576),
     "abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080"},
    {"UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf", UINT64_C(11520258240),
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
};
static const hf_file_spec qwen4_ud_q4_k_xl[] = {
    {"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", UINT64_C(24719106144),
     "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"},
    {"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", UINT64_C(11520258240),
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
};
static const hf_file_spec qwen4_ud_q5_k_m[] = {
    {"UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf", UINT64_C(27017822816),
     "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d"},
    {"UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf", UINT64_C(15360344256),
     "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"},
};
static const hf_file_spec qwen4_ud_q5_k_s[] = {
    {"UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf", UINT64_C(25898205792),
     "e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46"},
    {"UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00002-of-00002.gguf", UINT64_C(15360344256),
     "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"},
};
static const hf_file_spec qwen4_ud_q5_k_xl[] = {
    {"UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf", UINT64_C(27838636640),
     "22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3"},
    {"UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf", UINT64_C(15360344256),
     "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"},
};
static const hf_file_spec qwen4_ud_q6_k[] = {
    {"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", UINT64_C(29186981984),
     "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a"},
    {"UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf", UINT64_C(21760487616),
     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"},
};
static const hf_file_spec qwen4_ud_q6_k_xl[] = {
    {"UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", UINT64_C(30450999392),
     "106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33"},
    {"UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", UINT64_C(21760487616),
     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"},
};
static const hf_file_spec qwen4_ud_q8_k_xl[] = {
    {"UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", UINT64_C(40530169952),
     "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8"},
    {"UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf", UINT64_C(21760487616),
     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"},
};
static const hf_variant qwen4_variants[] = {
    {"UD-IQ4_XS", qwen4_ud_iq4_xs, COUNT(qwen4_ud_iq4_xs),
     "85a51187d937d87d799be9a10fa30732ee31432c", qwen4_previous},
    DISABLED("BF16"),
    VARIANT("Q8_0", qwen4_q8_0),
    DISABLED("UD-IQ1_M"),
    DISABLED("UD-IQ1_S"),
    DISABLED("UD-IQ2_M"),
    DISABLED("UD-IQ2_S"),
    DISABLED("UD-IQ2_XS"),
    DISABLED("UD-IQ2_XXS"),
    DISABLED("UD-IQ3_S"),
    DISABLED("UD-IQ3_XXS"),
    VARIANT("UD-IQ4_NL", qwen4_ud_iq4_nl),
    DISABLED("UD-Q2_K_XL"),
    DISABLED("UD-Q3_K_XL"),
    VARIANT("UD-Q4_K_M", qwen4_ud_q4_k_m),
    VARIANT("UD-Q4_K_S", qwen4_ud_q4_k_s),
    VARIANT("UD-Q4_K_XL", qwen4_ud_q4_k_xl),
    VARIANT("UD-Q5_K_M", qwen4_ud_q5_k_m),
    VARIANT("UD-Q5_K_S", qwen4_ud_q5_k_s),
    VARIANT("UD-Q5_K_XL", qwen4_ud_q5_k_xl),
    VARIANT("UD-Q6_K", qwen4_ud_q6_k),
    VARIANT("UD-Q6_K_XL", qwen4_ud_q6_k_xl),
    VARIANT("UD-Q8_K_XL", qwen4_ud_q8_k_xl),};

static const hf_file_spec bonsai_ptq1_0_mtp[] = {
    {"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", UINT64_C(6232818944),
     "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"},
};
static const hf_file_spec bonsai_ptq1_0[] = {
    {"Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", UINT64_C(5993834848),
     "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"},
};
static const hf_variant bonsai_variants[] = {
    VARIANT("PTQ1_0-mtp", bonsai_ptq1_0_mtp),
    DISABLED("PQ2_0"),
    DISABLED("PQ2_0-mtp"),
    VARIANT("PTQ1_0", bonsai_ptq1_0),
    DISABLED("Q2_0"),
    DISABLED("Q2_0-mtp"),};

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
