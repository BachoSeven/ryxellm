#!/usr/bin/env python3
"""Generate OpenCL C kernel families from src/gpu/cl/*.tmpl.cl into build/gen/."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CL_DIR = ROOT / "src" / "gpu" / "cl"
GEN_DIR = ROOT / "build" / "gen"


def render(tmpl_name: str, subs: dict[str, str]) -> str:
    text = (CL_DIR / tmpl_name).read_text()
    for k, v in subs.items():
        text = text.replace(f"@{k}@", v)
    return text


def load_sections(tmpl_name: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    cur = None
    for line in (CL_DIR / tmpl_name).read_text().splitlines():
        if line.startswith("// @@SECTION: ") and line.endswith("@@"):
            cur = line[len("// @@SECTION: "):-2].strip()
            sections[cur] = []
        elif cur is not None:
            sections[cur].append(line)
    return {k: "\n".join(v) for k, v in sections.items()}


def render_str(tmpl: str, subs: dict[str, str]) -> str:
    for k, v in subs.items():
        tmpl = tmpl.replace(f"@{k}@", v)
    return tmpl


def acc_decls_2d(nt_tiles: int, prefix0: str = "s0", prefix1: str = "s1") -> str:
    if nt_tiles == 1:
        return f"    float8 {prefix0}0 = 0.0f, {prefix1}0 = 0.0f;"
    r0 = ", ".join(f"{prefix0}{t} = 0.0f" for t in range(nt_tiles))
    r1 = ", ".join(f"{prefix1}{t} = 0.0f" for t in range(nt_tiles))
    return f"    float8 {r0};\n    float8 {r1};"


def write_tiles_std(nt_tiles: int) -> str:
    if nt_tiles == 1:
        return "    WRITE_TILE8(0, s00, s10);"
    lines = ["    WRITE_TILE8(0, s00, s10);"]
    for t in range(1, nt_tiles):
        lines.append(f"    if (nt_tiles > {t}) WRITE_TILE8({t * 8}, s0{t}, s1{t});")
    return "\n".join(lines)


def write_tiles_gu_silu(nt_tiles: int, macro: str = "WRITE_GU_SILU_TILE8") -> str:
    lines = [f"    {macro}(0, sg0, sg1_0, su0, su1_0);"]
    for t in range(1, nt_tiles):
        lines.append(f"    if (nt_tiles > {t}) {macro}({t * 8}, sg{t}, sg1_{t}, su{t}, su1_{t});")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. ACT_Q8 family (q4, q4_1, q5_k, q8/q8_0 x slm8, 16, 32, 64)
# ---------------------------------------------------------------------------

ACT_Q8_QUANTS = {
    "q4_slm8": {
        "wb_type": "uint8",
        "wp_stride": "(size_t)nb * 128",
        "dp_stride": "(size_t)nb * 8",
        "extra_slm_decl": "    __local int   slm_bias[@BK_STEP@][@NT_TOK@];\n",
        "extra_slm_load": "                slm_bias[bi][ti] = -8 * (int)(*(__global const short *)(ab + 4));\n",
        "extra_slm_zero": "                slm_bias[bi][ti] = 0;\n",
        "load_w": lambda idx: (
            f"                uint4 pk{idx} = intel_sub_group_block_read4(wp{idx} + (size_t)b * 32);\n"
            f"                wb{idx} = (uint8)(pk{idx} & 0x0f0f0f0fu, (pk{idx} >> 4) & 0x0f0f0f0fu);\n"
            f"                ws{idx} = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp{idx} + (size_t)b * 8)));\n"
            f"                wm{idx} = 0.0f;\n"
        ),
        "dpas": "intel_sub_group_i8_u8_matrix_mad_k32",
        "bias": "vload8(0, &slm_bias[bi][{t} * 8])",
        "post": lambda acc, d, ws, wm, da, ds: f"{acc} = fma(convert_float8({d}), {da} * {ws}, {acc});",
    },
    "q4": {
        "wb_type": "int8",
        "wp_stride": "(size_t)nb * 128",
        "dp_stride": "(size_t)nb * 8",
        "extra_slm_decl": "",
        "extra_slm_load": "",
        "extra_slm_zero": "",
        "load_w": lambda idx: (
            f"                wb{idx} = UNPACK_Q4_I8(intel_sub_group_block_read4(wp{idx} + (size_t)b * 32));\n"
            f"                ws{idx} = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp{idx} + (size_t)b * 8)));\n"
            f"                wm{idx} = 0.0f;\n"
        ),
        "dpas": "intel_sub_group_i8_i8_matrix_mad_k32",
        "bias": "(int8)0",
        "post": lambda acc, d, ws, wm, da, ds: f"{acc} = fma(convert_float8({d}), {da} * {ws}, {acc});",
    },
    "q4_1": {
        "wb_type": "uint8",
        "wp_stride": "(size_t)nb * 128",
        "dp_stride": "(size_t)nb * 16",
        "extra_slm_decl": "    __local float slm_dsig[@BK_STEP@][@NT_TOK@];\n",
        "extra_slm_load": "                slm_dsig[bi][ti] = da_v * (float)(*(__global const short *)(ab + 4));\n",
        "extra_slm_zero": "                slm_dsig[bi][ti] = 0.0f;\n",
        "load_w": lambda idx: (
            f"                uint4 pk{idx} = intel_sub_group_block_read4(wp{idx} + (size_t)b * 32);\n"
            f"                wb{idx} = (uint8)(pk{idx} & 0x0f0f0f0fu, (pk{idx} >> 4) & 0x0f0f0f0fu);\n"
            f"                ws{idx} = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)(dp{idx} + (size_t)b * 16)));\n"
            f"                wm{idx} = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)(dp{idx} + (size_t)b * 16 + 8)));\n"
        ),
        "dpas": "intel_sub_group_i8_u8_matrix_mad_k32",
        "bias": "(int8)0",
        "post": lambda acc, d, ws, wm, da, ds: f"{acc} = fma(convert_float8({d}), {da} * {ws}, fma({ds}, {wm}, {acc}));",
    },
    "q5_k": {
        "wb_type": "uint8",
        "wp_stride": "(size_t)nb * 160",
        "dp_stride": "(size_t)nb * 10",
        "extra_slm_decl": "    __local float slm_dsig[@BK_STEP@][@NT_TOK@];\n",
        "extra_slm_load": "                slm_dsig[bi][ti] = da_v * (float)(*(__global const short *)(ab + 4));\n",
        "extra_slm_zero": "                slm_dsig[bi][ti] = 0.0f;\n",
        "load_w": lambda idx: (
            f"                uint4 pk{idx} = intel_sub_group_block_read4(wp{idx} + (size_t)b * 40);\n"
            f"                uint  qh{idx} = intel_sub_group_block_read(wp{idx} + (size_t)b * 40 + 32);\n"
            f"                uint4 ml{idx} = (uint4)(qh{idx} & 0xFu, (qh{idx} >> 4) & 0xFu, (qh{idx} >> 8) & 0xFu, (qh{idx} >> 12) & 0xFu);\n"
            f"                uint4 mh{idx} = (uint4)((qh{idx} >> 16) & 0xFu, (qh{idx} >> 20) & 0xFu, (qh{idx} >> 24) & 0xFu, (qh{idx} >> 28) & 0xFu);\n"
            f"                wb{idx} = (uint8)((pk{idx} & 0x0f0f0f0fu) | ((ml{idx} * 0x02040810u) & 0x10101010u),\n"
            f"                                ((pk{idx} >> 4) & 0x0f0f0f0fu) | ((mh{idx} * 0x02040810u) & 0x10101010u));\n"
            f"                const __global ushort *kdp{idx} = (const __global ushort *)(dp{idx}) + (size_t)(b >> 3) * 80;\n"
            f"                float dk{idx}  = (float)as_half(intel_sub_group_block_read_us(kdp{idx}));\n"
            f"                float dmk{idx} = (float)as_half(intel_sub_group_block_read_us(kdp{idx} + 8));\n"
            f"                ushort sc{idx} = intel_sub_group_block_read_us(kdp{idx} + 16 + (b & 7) * 8);\n"
            f"                ws{idx} = dk{idx} * (float)(sc{idx} & 0xFFu);\n"
            f"                wm{idx} = -(dmk{idx} * (float)(sc{idx} >> 8));\n"
        ),
        "dpas": "intel_sub_group_i8_u8_matrix_mad_k32",
        "bias": "(int8)0",
        "post": lambda acc, d, ws, wm, da, ds: f"{acc} = fma(convert_float8({d}), {da} * {ws}, fma({ds}, {wm}, {acc}));",
    },
    "q8": {
        "wb_type": "int8",
        "wp_stride": "(size_t)nb * 256",
        "dp_stride": "(size_t)nb * 8",
        "extra_slm_decl": "",
        "extra_slm_load": "",
        "extra_slm_zero": "",
        "load_w": lambda idx: (
            f"                uint4 lo{idx} = intel_sub_group_block_read4(wp{idx} + (size_t)b * 64);\n"
            f"                uint4 hi{idx} = intel_sub_group_block_read4(wp{idx} + (size_t)b * 64 + 32);\n"
            f"                wb{idx} = as_int8((uint8)(lo{idx}, hi{idx}));\n"
            f"                ws{idx} = (float)as_half(intel_sub_group_block_read_us((const __global ushort *)(dp{idx} + (size_t)b * 8)));\n"
            f"                wm{idx} = 0.0f;\n"
        ),
        "dpas": "intel_sub_group_i8_i8_matrix_mad_k32",
        "bias": "(int8)0",
        "post": lambda acc, d, ws, wm, da, ds: f"{acc} = fma(convert_float8({d}), {da} * {ws}, {acc});",
    },
}

SLM_CFGS = {
    8:  {"nt_tiles": 1, "bk_step": 16, "idx_lim": 128, "idx_shift": 4, "wg_size": 32,  "nsg": 4},
    16: {"nt_tiles": 2, "bk_step": 16, "idx_lim": 256, "idx_shift": 4, "wg_size": 64,  "nsg": 8},
    32: {"nt_tiles": 4, "bk_step": 8,  "idx_lim": 256, "idx_shift": 3, "wg_size": 64,  "nsg": 8},
    64: {"nt_tiles": 8, "bk_step": 8,  "idx_lim": 512, "idx_shift": 3, "wg_size": 128, "nsg": 16},
}

ACT_Q8_SPECS = [
    ("gemm_q4_xmx_slm8",     "q4_slm8", 8),
    ("gemm_q4_1_xmx_slm8",   "q4_1",    8),
    ("gemm_q5_k_xmx_slm8",   "q5_k",    8),
    ("gemm_q8_xmx_slm8",     "q8",      8),
    ("gemm_q4_xmx_slm16",    "q4",      16),
    ("gemm_q4_xmx_slm32",    "q4",      32),
    ("gemm_q4_xmx_slm64",    "q4",      64),
    ("gemm_q4_1_xmx_slm16",  "q4_1",    16),
    ("gemm_q4_1_xmx_slm32",  "q4_1",    32),
    ("gemm_q4_1_xmx_slm64",  "q4_1",    64),
    ("gemm_q5_k_xmx_slm16",  "q5_k",    16),
    ("gemm_q5_k_xmx_slm32",  "q5_k",    32),
    ("gemm_q5_k_xmx_slm64",  "q5_k",    64),
    ("gemm_q8_0_xmx_slm16",  "q8",      16),
    ("gemm_q8_0_xmx_slm32",  "q8",      32),
    ("gemm_q8_0_xmx_slm64",  "q8",      64),
]


def gen_act_q8() -> list[str]:
    out = []
    for kname, qkey, nt in ACT_Q8_SPECS:
        q = ACT_Q8_QUANTS[qkey]
        cfg = SLM_CFGS[nt]
        nt_tiles = cfg["nt_tiles"]
        use_dsig = "slm_dsig" in q["extra_slm_decl"]
        swizzle = (
            "    int _sw_t, _sw_r;\n    ADAPTIVE_SWIZZLE_WG_T_R(_sw_t, _sw_r, nb);\n"
            if nt == 64 else
            "    const int _sw_t = (int)get_group_id(1), _sw_r = (int)get_group_id(0);\n"
        )

        def step_pair(t):
            bias = q["bias"].format(t=t)
            ds = f"vload8(0, &slm_dsig[bi][{t} * 8])" if use_dsig else "0.0f"
            d0 = f"{q['dpas']}(_q, wb0, {bias})"
            d1 = f"{q['dpas']}(_q, wb1, {bias})"
            p0 = q["post"](f"s0{t}", d0, "ws0", "wm0", "_da", ds)
            p1 = q["post"](f"s1{t}", d1, "ws1", "wm1", "_da", ds)
            cond = f"if (nt_tiles > {t}) " if t > 0 else ""
            return (
                f"                    {cond}{{\n"
                f"                        int8 _q = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][{t} << 6]));\n"
                f"                        float8 _da = vload8(0, &slm_d[bi][{t} * 8]);\n"
                f"                        {p0}\n"
                f"                        {p1}\n"
                f"                    }}"
            )

        def step_single(t):
            bias = q["bias"].format(t=t)
            ds = f"vload8(0, &slm_dsig[bi][{t} * 8])" if use_dsig else "0.0f"
            d0 = f"{q['dpas']}(_q, wb0, {bias})"
            p0 = q["post"](f"s0{t}", d0, "ws0", "wm0", "_da", ds)
            cond = f"if (nt_tiles > {t}) " if t > 0 else ""
            return (
                f"                    {cond}{{\n"
                f"                        int8 _q = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_q[bi][{t} << 6]));\n"
                f"                        float8 _da = vload8(0, &slm_d[bi][{t} * 8]);\n"
                f"                        {p0}\n"
                f"                    }}"
            )

        subs = {
            "KERNEL_NAME": kname,
            "NT_TOK": str(nt),
            "NT_TILES": str(nt_tiles),
            "BK_STEP": str(cfg["bk_step"]),
            "IDX_LIM": str(cfg["idx_lim"]),
            "IDX_SHIFT": str(cfg["idx_shift"]),
            "WG_SIZE": str(cfg["wg_size"]),
            "NSG": str(cfg["nsg"]),
            "WP_STRIDE": q["wp_stride"],
            "DP_STRIDE": q["dp_stride"],
            "WB_TYPE": q["wb_type"],
            "SWIZZLE_SETUP": swizzle,
            "ACC_DECLS": acc_decls_2d(nt_tiles),
            "LOAD_W0": q["load_w"](0),
            "LOAD_W1": q["load_w"](1),
            "DPAS_PAIR_LOOP": "\n".join(step_pair(t) for t in range(nt_tiles)),
            "DPAS_SINGLE_LOOP": "\n".join(step_single(t) for t in range(nt_tiles)),
            "WRITE_TILES": write_tiles_std(nt_tiles),
        }
        # Two-pass render so @BK_STEP@ / @NT_TOK@ inside EXTRA_SLM_* also expand
        code = render("gemm_q_act_q8.tmpl.cl", {
            **subs,
            "EXTRA_SLM_DECL": q["extra_slm_decl"],
            "EXTRA_SLM_LOAD": q["extra_slm_load"],
            "EXTRA_SLM_ZERO": q["extra_slm_zero"],
        })
        for k in ("BK_STEP", "NT_TOK"):
            code = code.replace(f"@{k}@", subs[k])
        out.append(code)
    return out


# ---------------------------------------------------------------------------
# 2. ACT_F16 & GROUPED_F16 families (29 kernels)
# ---------------------------------------------------------------------------

def f16_dpas_step(nt_tiles: int, two_rows: bool, mode: str) -> str:
    lines = []
    for t in range(nt_tiles):
        ind = "                    "
        cond = f"if (nt_tiles > {t}) " if t > 0 else ""
        lines.append(f"{ind}{cond}{{")
        lines.append(f"{ind}    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][{t} << 6]));")
        lines.append(f"{ind}    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][{t} << 6]));")
        if mode == "std":
            lines.append(f"{ind}    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);")
            lines.append(f"{ind}    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);")
            lines.append(f"{ind}    s0{t} = fma(_d0, ws0, s0{t});")
            if two_rows:
                lines.append(f"{ind}    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);")
                lines.append(f"{ind}    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);")
                lines.append(f"{ind}    s1{t} = fma(_d1, ws1, s1{t});")
        elif mode == "asum":
            lines.append(f"{ind}    float8 _as = vload8(0, &slm_asum[bi][{t} * 8]);")
            lines.append(f"{ind}    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);")
            lines.append(f"{ind}    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, _d0);")
            lines.append(f"{ind}    s0{t} = fma(_d0, ws0, fma(_as, wm0, s0{t}));")
            if two_rows:
                lines.append(f"{ind}    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);")
                lines.append(f"{ind}    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, _d1);")
                lines.append(f"{ind}    s1{t} = fma(_d1, ws1, fma(_as, wm1, s1{t}));")
        elif mode == "split_ws":
            lines.append(f"{ind}    float8 _d0l = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, (float8)0.0f);")
            lines.append(f"{ind}    float8 _d0h = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, (float8)0.0f);")
            lines.append(f"{ind}    s0{t} = fma(_d0l, ws0_lo, fma(_d0h, ws0_hi, s0{t}));")
            if two_rows:
                lines.append(f"{ind}    float8 _d1l = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, (float8)0.0f);")
                lines.append(f"{ind}    float8 _d1h = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, (float8)0.0f);")
                lines.append(f"{ind}    s1{t} = fma(_d1l, ws1_lo, fma(_d1h, ws1_hi, s1{t}));")
        elif mode == "bf16":
            lines.append(f"{ind}    s0{t} = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf0_lo, s0{t});")
            if two_rows:
                lines.append(f"{ind}    s1{t} = intel_sub_group_f16_f16_matrix_mad_k16(_alo, bf1_lo, s1{t});")
            lines.append(f"{ind}    s0{t} = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf0_hi, s0{t});")
            if two_rows:
                lines.append(f"{ind}    s1{t} = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, bf1_hi, s1{t});")
        lines.append(f"{ind}}}")
    return "\n".join(lines)


def f16_load_q4(n_rows: int) -> str:
    lines = ["                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 pk{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 32);",
            f"                    float ws{i} = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp{i} + (size_t)b * 8)));",
            f"                    int8 bf{i}_lo = unpack_s8x16_to_f16_b(((pk{i} & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);",
            f"                    int8 bf{i}_hi = unpack_s8x16_to_f16_b((((pk{i} >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);",
        ])
    return "\n".join(lines)


def f16_load_q4_1(n_rows: int) -> str:
    lines = ["                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 pk{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 32);",
            f"                    ushort2 dsm{i} = intel_sub_group_block_read_us2((__global const ushort *)(dp{i} + (size_t)b * 16));",
            f"                    float ws{i} = (float)as_half(dsm{i}.x);",
            f"                    float wm{i} = (float)as_half(dsm{i}.y);",
            f"                    int8 bf{i}_lo = unpack_u8x16_to_f16_b(pk{i} & 0x0f0f0f0fu);",
            f"                    int8 bf{i}_hi = unpack_u8x16_to_f16_b((pk{i} >> 4) & 0x0f0f0f0fu);",
        ])
    return "\n".join(lines)


def f16_load_q5_k(n_rows: int) -> str:
    lines = ["                    const int sb = half_sb * 4 + bi;", "                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 pk{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 40);",
            f"                    uint  qh{i} = intel_sub_group_block_read(wp{i} + (size_t)b * 40 + 32);",
            f"                    uint4 ml{i} = (uint4)(qh{i} & 0xFu, (qh{i} >> 4) & 0xFu, (qh{i} >> 8) & 0xFu, (qh{i} >> 12) & 0xFu);",
            f"                    uint4 mh{i} = (uint4)((qh{i} >> 16) & 0xFu, (qh{i} >> 20) & 0xFu, (qh{i} >> 24) & 0xFu, (qh{i} >> 28) & 0xFu);",
            f"                    int8 bf{i}_lo = unpack_u8x16_to_f16_b((pk{i} & 0x0f0f0f0fu) | ((ml{i} * 0x02040810u) & 0x10101010u));",
            f"                    int8 bf{i}_hi = unpack_u8x16_to_f16_b(((pk{i} >> 4) & 0x0f0f0f0fu) | ((mh{i} * 0x02040810u) & 0x10101010u));",
            f"                    ushort sc{i} = intel_sub_group_block_read_us(dp{i} + (size_t)kb * 80 + 16 + sb * 8);",
            f"                    float ws{i} = d{i} * (float)(sc{i} & 0xFFu);",
            f"                    float wm{i} = -(dm{i} * (float)(sc{i} >> 8));",
        ])
    return "\n".join(lines)


def f16_load_q6_k(n_rows: int) -> str:
    lines = ["                    const int sb = half_sb * 4 + bi;", "                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 lo{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 64);",
            f"                    uint4 hi{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 64 + 32);",
            f"                    ushort scm{i} = intel_sub_group_block_read_us(dp{i} + (size_t)kb * 72 + 8 + sb * 8);",
            f"                    float ws{i}_lo = d{i} * (float)(char)(scm{i} & 0xFFu);",
            f"                    float ws{i}_hi = d{i} * (float)(char)(scm{i} >> 8);",
            f"                    int8 bf{i}_lo = unpack_s8x16_to_f16_b(lo{i});",
            f"                    int8 bf{i}_hi = unpack_s8x16_to_f16_b(hi{i});",
        ])
    return "\n".join(lines)


def f16_load_q8(n_rows: int) -> str:
    lines = ["                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 lo{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 64);",
            f"                    uint4 hi{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 64 + 32);",
            f"                    float ws{i} = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp{i} + (size_t)b * 8)));",
            f"                    int8 bf{i}_lo = unpack_s8x16_to_f16_b(lo{i});",
            f"                    int8 bf{i}_hi = unpack_s8x16_to_f16_b(hi{i});",
        ])
    return "\n".join(lines)


def f16_load_bf16(n_rows: int) -> str:
    lines = ["                    const size_t k = (size_t)(b0 + bi) * 32;"]
    for i in range(n_rows):
        lines.extend([
            f"                    int8 bf{i}_lo = unpack_bf16x16_to_f16_b(wr{i} + k);",
            f"                    int8 bf{i}_hi = unpack_bf16x16_to_f16_b(wr{i} + k + 16);",
        ])
    return "\n".join(lines)


def f16_load_iq4_nl(n_rows: int) -> str:
    lines = ["                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 pk{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 32);",
            f"                    float ws{i} = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(dp{i} + (size_t)b * 8)));",
            f"                    int8 bf{i}_lo = unpack_iq4nl_lo_to_f16_b(pk{i}, slm_iq4);",
            f"                    int8 bf{i}_hi = unpack_iq4nl_hi_to_f16_b(pk{i}, slm_iq4);",
        ])
    return "\n".join(lines)


def f16_load_nvfp4(n_rows: int) -> str:
    lines = ["                    const int b = b0 + bi;"]
    for i in range(n_rows):
        lines.extend([
            f"                    uint4 pk{i} = intel_sub_group_block_read4(wp{i} + (size_t)b * 32);",
            f"                    uint ds{i} = (uint)intel_sub_group_block_read_us(dp{i} + (size_t)b * 8);",
            f"                    float ws{i}_lo = gpu_ue4m3_to_f32(ds{i} & 0xFFu);",
            f"                    float ws{i}_hi = gpu_ue4m3_to_f32(ds{i} >> 8);",
            f"                    int8 bf{i}_lo = unpack_nvfp4_sub_to_f16_b(pk{i}.s01, slm_fp4);",
            f"                    int8 bf{i}_hi = unpack_nvfp4_sub_to_f16_b(pk{i}.s23, slm_fp4);",
        ])
    return "\n".join(lines)


F16_QUANTS = {
    "q4": {
        "extra_slm": "", "lut_init": "", "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);\n"
            "    __global const uint *wp1 = wp0 + (size_t)nb * 32;\n"
            "    __global const half *dp0 = wd + (size_t)g0 * nb * 8;\n"
            "    __global const half *dp1 = dp0 + (size_t)nb * 8;"
        ),
        "load": f16_load_q4, "dpas_mode": "std", "kb_loop": None,
    },
    "q4_1": {
        "extra_slm": "    __local float slm_asum[4][@NT_TOK@];\n",
        "lut_init": "",
        "asum_load": "                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);\n",
        "asum_zero": "                slm_asum[bi][ti] = 0.0f;\n",
        "weight_ptrs": (
            "    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);\n"
            "    __global const uint *wp1 = wp0 + (size_t)nb * 32;\n"
            "    __global const half *dp0 = wd + (size_t)g0 * nb * 16;\n"
            "    __global const half *dp1 = dp0 + (size_t)nb * 16;"
        ),
        "load": f16_load_q4_1, "dpas_mode": "asum", "kb_loop": None,
    },
    "q5_k": {
        "extra_slm": "    __local float slm_asum[4][@NT_TOK@];\n",
        "lut_init": "",
        "asum_load": "                slm_asum[bi][ti] = sum_f16x32_pair(lo_u, hi_u);\n",
        "asum_zero": "                slm_asum[bi][ti] = 0.0f;\n",
        "weight_ptrs": (
            "    const int nb_k = nb >> 3;\n"
            "    __global const uint   *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 160);\n"
            "    __global const uint   *wp1 = wp0 + (size_t)nb * 40;\n"
            "    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 80;\n"
            "    __global const ushort *dp1 = dp0 + (size_t)nb_k * 80;"
        ),
        "load": f16_load_q5_k, "dpas_mode": "asum", "kb_loop": "q5_k",
    },
    "q6_k": {
        "extra_slm": "", "lut_init": "", "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    const int nb_k = nb >> 3;\n"
            "    __global const uint   *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);\n"
            "    __global const uint   *wp1 = wp0 + (size_t)nb * 64;\n"
            "    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb_k * 72;\n"
            "    __global const ushort *dp1 = dp0 + (size_t)nb_k * 72;"
        ),
        "load": f16_load_q6_k, "dpas_mode": "split_ws", "kb_loop": "q6_k",
    },
    "q8": {
        "extra_slm": "", "lut_init": "", "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 256);\n"
            "    __global const uint *wp1 = wp0 + (size_t)nb * 64;\n"
            "    __global const half *dp0 = wd + (size_t)g0 * nb * 8;\n"
            "    __global const half *dp1 = dp0 + (size_t)nb * 8;"
        ),
        "load": f16_load_q8, "dpas_mode": "std", "kb_loop": None,
    },
    "bf16": {
        "extra_slm": "", "lut_init": "", "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    const size_t k_stride = (size_t)nb * 32;\n"
            "    __global const ushort *wr0 = (__global const ushort *)wqs + (size_t)(g0 * 8 + lane) * k_stride;\n"
            "    __global const ushort *wr1 = wr0 + 8 * k_stride;"
        ),
        "load": f16_load_bf16, "dpas_mode": "bf16", "kb_loop": None,
    },
    "iq4_nl": {
        "extra_slm": "    __local half slm_iq4[16];\n",
        "lut_init": (
            "    if (lid < 16) {\n"
            "        const char kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };\n"
            "        slm_iq4[lid] = (half)kv[lid];\n"
            "    }\n"
        ),
        "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);\n"
            "    __global const uint *wp1 = wp0 + (size_t)nb * 32;\n"
            "    __global const half *dp0 = wd + (size_t)g0 * nb * 8;\n"
            "    __global const half *dp1 = dp0 + (size_t)nb * 8;"
        ),
        "load": f16_load_iq4_nl, "dpas_mode": "std", "kb_loop": None,
    },
    "nvfp4": {
        "extra_slm": "    __local half slm_fp4[16];\n",
        "lut_init": (
            "    if (lid < 16) {\n"
            "        const char kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };\n"
            "        slm_fp4[lid] = (half)kv[lid];\n"
            "    }\n"
        ),
        "asum_load": "", "asum_zero": "",
        "weight_ptrs": (
            "    __global const uint *wp0 = (__global const uint *)(wqs + (size_t)g0 * nb * 128);\n"
            "    __global const uint *wp1 = wp0 + (size_t)nb * 32;\n"
            "    __global const ushort *dp0 = (__global const ushort *)wd + (size_t)g0 * nb * 8;\n"
            "    __global const ushort *dp1 = dp0 + (size_t)nb * 8;"
        ),
        "load": f16_load_nvfp4, "dpas_mode": "split_ws", "kb_loop": None,
    },
}

ACT_F16_SPECS = [
    ("gemm_q4_f16_xmx_slm64",      "q4",     64, False),
    ("gemm_q4_1_f16_xmx_slm8",     "q4_1",   8,  False),
    ("gemm_q4_1_f16_xmx_slm16",    "q4_1",   16, False),
    ("gemm_q4_1_f16_xmx_slm64",    "q4_1",   64, False),
    ("gemm_q5_k_f16_xmx_slm64",    "q5_k",   64, False),
    ("gemm_q6_k_f16_xmx_slm8",     "q6_k",   8,  False),
    ("gemm_q6_k_f16_xmx_slm16",    "q6_k",   16, False),
    ("gemm_q6_k_f16_xmx_slm64",    "q6_k",   64, False),
    ("gemm_q8_f16_xmx_slm8",       "q8",     8,  False),
    ("gemm_q8_f16_xmx_slm16",      "q8",     16, False),
    ("gemm_q8_f16_xmx_slm64",      "q8",     64, False),
    ("gemm_bf16_f16_xmx_slm8",     "bf16",   8,  False),
    ("gemm_bf16_f16_xmx_slm16",    "bf16",   16, False),
    ("gemm_bf16_f16_xmx_slm64",    "bf16",   64, False),
    ("gemm_iq4_nl_f16_xmx_slm8",   "iq4_nl", 8,  False),
    ("gemm_iq4_nl_f16_xmx_slm16",  "iq4_nl", 16, False),
    ("gemm_iq4_nl_f16_xmx_slm64",  "iq4_nl", 64, False),
    ("gemm_nvfp4_f16_xmx_slm8",    "nvfp4",  8,  False),
    ("gemm_nvfp4_f16_xmx_slm16",   "nvfp4",  16, False),
    ("gemm_nvfp4_f16_xmx_slm64",   "nvfp4",  64, False),
    # Grouped MoE kernels (share exact same body, different header/tile setup)
    ("gemm_nvfp4_f16_xmx_grouped_slm8",   "nvfp4",  8,  True),
    ("gemm_nvfp4_f16_xmx_grouped_slm16",  "nvfp4",  16, True),
    ("gemm_q8_f16_xmx_grouped_slm8",      "q8",     8,  True),
    ("gemm_q8_f16_xmx_grouped_slm16",     "q8",     16, True),
    ("gemm_iq4_nl_f16_xmx_grouped_slm8",  "iq4_nl", 8,  True),
    ("gemm_iq4_nl_f16_xmx_grouped_slm16", "iq4_nl", 16, True),
    ("gemm_iq4_nl_f16_xmx_grouped_slm32", "iq4_nl", 32, True),
    ("gemm_q4_1_f16_xmx_grouped_slm8",    "q4_1",   8,  True),
    ("gemm_q4_1_f16_xmx_grouped_slm16",   "q4_1",   16, True),
    ("gemm_q4_1_f16_xmx_grouped_slm32",   "q4_1",   32, True),
    ("gemm_q4_1_f16_xmx_grouped_slm64",   "q4_1",   64, True),
]


def gen_act_f16() -> list[str]:
    out = []
    for kname, qkey, nt, grouped in ACT_F16_SPECS:
        q = F16_QUANTS[qkey]
        cfg = SLM_CFGS[nt]
        nt_tiles = cfg["nt_tiles"]
        nsg = cfg["nsg"]
        wg_size = cfg["wg_size"]
        idx_lim = 4 * nt

        if grouped:
            params = (
                "    __global const uchar *wqs_base,\n"
                "    __global const half *wd_base,\n"
                "    __global float *y,\n"
                "    __global const half * restrict A,\n"
                "    __global const int4 * restrict tiles,\n"
                "    __global const int * restrict n_tiles_ptr,\n"
                "    ulong wqs_stride, ulong wd_stride,\n"
                "    int out_rows, int ldy, int nb, int ld_a\n"
            )
            early_ret = "    const int tile_idx = (int)get_group_id(1);\n    if (tile_idx >= n_tiles_ptr[0]) return;\n"
            task_setup = ""
            tile_setup = (
                f"    const int4 td = tiles[tile_idx];\n"
                f"    const int exp_id = td.s0;\n"
                f"    const int tb     = td.s1 + td.s3;\n"
                f"    const int nbt    = td.s2 - td.s3 < {nt} ? td.s2 - td.s3 : {nt};\n"
                f"    const int g0     = ((int)get_group_id(0) * {nsg} + sg_id) * 2;\n"
                f"    __global const uchar *wqs = wqs_base + (size_t)exp_id * (size_t)wqs_stride;\n"
                f"    __global const half  *wd  = wd_base  + (size_t)exp_id * (size_t)wd_stride;\n"
            )
        else:
            params = (
                "    __global const uchar *wqs0, __global const half *wd0, __global float *y0,\n"
                "    __global const uchar *wqs1, __global const half *wd1, __global float *y1,\n"
                "    __global const uchar *wqs2, __global const half *wd2, __global float *y2,\n"
                "    __global const uchar *wqs3, __global const half *wd3, __global float *y3,\n"
                "    __global const half * restrict A,\n"
                "    int4 wg_end, int4 out_rows4, int4 ldy4,\n"
                "    int nb, int ld_a, int n_tok\n"
            )
            early_ret = ""
            if nt == 64:
                task_setup = (
                    "    int _sw_r, _sw_t;\n"
                    "    ADAPTIVE_SWIZZLE_WG_R_T(_sw_r, _sw_t, nb);\n"
                    "    SELECT_TASK(_sw_r);\n"
                    + ("    (void)wd;\n" if qkey == "bf16" else "")
                )
                tile_setup = (
                    f"    const int g0    = (local_wg * {nsg} + sg_id) * 2;\n"
                    f"    const int tb    = _sw_t * {nt};\n"
                    f"    const int nbt   = n_tok - tb < {nt} ? n_tok - tb : {nt};\n"
                )
            else:
                task_setup = "    SELECT_TASK((int)get_group_id(0));\n" + ("    (void)wd;\n" if qkey == "bf16" else "")
                tile_setup = (
                    f"    const int g0    = (local_wg * {nsg} + sg_id) * 2;\n"
                    f"    const int tb    = (int)get_group_id(1) * {nt};\n"
                    f"    const int nbt   = n_tok - tb < {nt} ? n_tok - tb : {nt};\n"
                )

        if q["kb_loop"] == "q5_k":
            outer_begin = (
                "    for (int kb = 0; kb < nb_k; kb++) {\n"
                "        float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;\n"
                "        if (valid_g0) {\n"
                "            d0  = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80));\n"
                "            dm0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 8));\n"
                "            if (valid_g1) {\n"
                "                d1  = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80));\n"
                "                dm1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 8));\n"
                "            }\n"
                "        }\n"
                "        for (int half_sb = 0; half_sb < 2; half_sb++) {\n"
                "            const int b0 = kb * 8 + half_sb * 4;"
            )
            outer_end = "        }\n    }"
            bk_cond, bk_var = "1", "4"
        elif q["kb_loop"] == "q6_k":
            outer_begin = (
                "    for (int kb = 0; kb < nb_k; kb++) {\n"
                "        float d0 = 0.0f, d1 = 0.0f;\n"
                "        if (valid_g0) {\n"
                "            d0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 72));\n"
                "            if (valid_g1) d1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 72));\n"
                "        }\n"
                "        for (int half_sb = 0; half_sb < 2; half_sb++) {\n"
                "            const int b0 = kb * 8 + half_sb * 4;"
            )
            outer_end = "        }\n    }"
            bk_cond, bk_var = "1", "4"
        else:
            outer_begin = (
                "    for (int b0 = 0; b0 < nb; b0 += 4) {\n"
                "        const int bk = nb - b0 < 4 ? nb - b0 : 4;"
            )
            outer_end = "    }"
            bk_cond, bk_var = "bi < bk", "bk"

        subs = {
            "KERNEL_NAME": kname,
            "KERNEL_PARAMS": params,
            "EARLY_RETURN": early_ret,
            "NT_TOK": str(nt),
            "NT_TILES": str(nt_tiles),
            "IDX_LIM": str(idx_lim),
            "WG_SIZE": str(wg_size),
            "TASK_SETUP": task_setup,
            "LUT_INIT": q["lut_init"],
            "TILE_SETUP": tile_setup,
            "WEIGHT_PTRS": q["weight_ptrs"],
            "ACC_DECLS": acc_decls_2d(nt_tiles),
            "OUTER_LOOP_BEGIN": outer_begin,
            "OUTER_LOOP_END": outer_end,
            "BK_COND": bk_cond,
            "BK_VAR": bk_var,
            "ASUM_LOAD": q["asum_load"],
            "ASUM_ZERO": q["asum_zero"],
            "LOAD_W2": q["load"](2),
            "LOAD_W1": q["load"](1),
            "DPAS_STEP2": f16_dpas_step(nt_tiles, True, q["dpas_mode"]),
            "DPAS_STEP1": f16_dpas_step(nt_tiles, False, q["dpas_mode"]),
            "WRITE_TILES": write_tiles_std(nt_tiles),
        }
        code = render("gemm_q_act_f16.tmpl.cl", {
            **subs,
            "EXTRA_SLM_DECL": q["extra_slm"],
        })
        code = code.replace("@NT_TOK@", str(nt))
        out.append(code)
    return out


# ---------------------------------------------------------------------------
# 3. ACT_F32 family (q4, q4_1, q5_k, q8 x slm64)
# ---------------------------------------------------------------------------

def f32_dpas_step(two_rows: bool, asum: bool) -> str:
    lines = []
    for t in range(8):
        ind = "                    "
        cond = f"if (nt_tiles > {t}) " if t > 0 else ""
        lines.append(f"{ind}{cond}{{")
        lines.append(f"{ind}    int8 _hlo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_lo[bi2][{t} << 6]));")
        lines.append(f"{ind}    int8 _hhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_ahi_hi[bi2][{t} << 6]));")
        lines.append(f"{ind}    int8 _llo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_lo[bi2][{t} << 6]));")
        lines.append(f"{ind}    int8 _lhi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_alo_hi[bi2][{t} << 6]));")
        if asum:
            lines.append(f"{ind}    float8 _as = vload8(0, &slm_asum[bi2][{t} * 8]);")
        lines.append(f"{ind}    float8 _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf0_lo, (float8)0.0f);")
        lines.append(f"{ind}    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf0_hi, _d0);")
        lines.append(f"{ind}    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf0_lo, _d0);")
        lines.append(f"{ind}    _d0 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf0_hi, _d0);")
        if asum:
            lines.append(f"{ind}    s0{t} = fma(_d0, ws0, fma(_as, wm0, s0{t}));")
        else:
            lines.append(f"{ind}    s0{t} = fma(_d0, ws0, s0{t});")
        if two_rows:
            lines.append(f"{ind}    float8 _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hlo, bf1_lo, (float8)0.0f);")
            lines.append(f"{ind}    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_hhi, bf1_hi, _d1);")
            lines.append(f"{ind}    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_llo, bf1_lo, _d1);")
            lines.append(f"{ind}    _d1 = intel_sub_group_f16_f16_matrix_mad_k16(_lhi, bf1_hi, _d1);")
            if asum:
                lines.append(f"{ind}    s1{t} = fma(_d1, ws1, fma(_as, wm1, s1{t}));")
            else:
                lines.append(f"{ind}    s1{t} = fma(_d1, ws1, s1{t});")
        lines.append(f"{ind}}}")
    return "\n".join(lines)


ACT_F32_SPECS = [
    ("gemm_q4_f32_xmx_slm64",   "q4"),
    ("gemm_q4_1_f32_xmx_slm64", "q4_1"),
    ("gemm_q5_k_f32_xmx_slm64", "q5_k"),
    ("gemm_q8_f32_xmx_slm64",   "q8"),
]


def gen_act_f32() -> list[str]:
    out = []
    for kname, qkey in ACT_F32_SPECS:
        q = F16_QUANTS[qkey]
        asum = (q["dpas_mode"] == "asum")
        if q["kb_loop"] == "q5_k":
            outer_begin = (
                "    for (int kb = 0; kb < nb_k; kb++) {\n"
                "        float d0 = 0.0f, dm0 = 0.0f, d1 = 0.0f, dm1 = 0.0f;\n"
                "        if (valid_g0) {\n"
                "            d0  = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80));\n"
                "            dm0 = (float)as_half(intel_sub_group_block_read_us(dp0 + (size_t)kb * 80 + 8));\n"
                "            if (valid_g1) {\n"
                "                d1  = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80));\n"
                "                dm1 = (float)as_half(intel_sub_group_block_read_us(dp1 + (size_t)kb * 80 + 8));\n"
                "            }\n"
                "        }\n"
                "        for (int sub = 0; sub < 4; sub++) {\n"
                "            const int b0 = kb * 8 + sub * 2;"
            )
            outer_end = "        }\n    }"
            bk_cond, bk_var = "1", "2"
            load_w2 = q["load"](2).replace("const int sb = half_sb * 4 + bi;", "const int sb = sub * 2 + bi2;").replace("const int b = b0 + bi;", "const int b = b0 + bi2;")
            load_w1 = q["load"](1).replace("const int sb = half_sb * 4 + bi;", "const int sb = sub * 2 + bi2;").replace("const int b = b0 + bi;", "const int b = b0 + bi2;")
        else:
            outer_begin = (
                "    for (int b0 = 0; b0 < nb; b0 += 2) {\n"
                "        const int bk = nb - b0 < 2 ? nb - b0 : 2;"
            )
            outer_end = "    }"
            bk_cond, bk_var = "bi < bk", "bk"
            load_w2 = q["load"](2).replace("const int b = b0 + bi;", "const int b = b0 + bi2;")
            load_w1 = q["load"](1).replace("const int b = b0 + bi;", "const int b = b0 + bi2;")

        code = render("gemm_q_act_f32.tmpl.cl", {
            "KERNEL_NAME": kname,
            "EXTRA_SLM_DECL": "    __local float slm_asum[2][64];\n" if asum else "",
            "WEIGHT_PTRS": q["weight_ptrs"],
            "OUTER_LOOP_BEGIN": outer_begin,
            "OUTER_LOOP_END": outer_end,
            "BK_COND": bk_cond,
            "BK_VAR": bk_var,
            "F32_SLM_LOAD": "            LOAD_F32_SPLIT_SLM_SUM(ap, bi, qoff, ti);" if asum else "            LOAD_F32_SPLIT_SLM(ap, bi, qoff);",
            "ASUM_ZERO": "            slm_asum[bi][ti] = 0.0f;" if asum else "",
            "LOAD_W2": load_w2,
            "LOAD_W1": load_w1,
            "DPAS_STEP2": f32_dpas_step(True, asum),
            "DPAS_STEP1": f32_dpas_step(False, asum),
            "WRITE_TILES": write_tiles_std(8),
        })
        out.append(code)
    return out


# ---------------------------------------------------------------------------
# 4. GROUPED_GU_SILU family (iq4_nl x slm8, 16, 32, 64)
# ---------------------------------------------------------------------------

def gen_grouped_gu_silu() -> list[str]:
    out = []
    for nt in (8, 16, 32, 64):
        cfg = SLM_CFGS[nt]
        nt_tiles = cfg["nt_tiles"]
        if nt_tiles == 1:
            acc_decls = "    float8 sg0 = 0.0f, sg1_0 = 0.0f, su0 = 0.0f, su1_0 = 0.0f;"
        else:
            acc_decls = (
                "    float8 " + ", ".join(f"sg{t} = 0.0f" for t in range(nt_tiles)) + ";\n"
                "    float8 " + ", ".join(f"sg1_{t} = 0.0f" for t in range(nt_tiles)) + ";\n"
                "    float8 " + ", ".join(f"su{t} = 0.0f" for t in range(nt_tiles)) + ";\n"
                "    float8 " + ", ".join(f"su1_{t} = 0.0f" for t in range(nt_tiles)) + ";"
            )

        def gu_dpas(row_idx: int) -> str:
            ind = "                " if row_idx == 0 else "                    "
            g_acc = "sg" if row_idx == 0 else "sg1_"
            u_acc = "su" if row_idx == 0 else "su1_"
            ws = f"ws{row_idx}"
            uws = f"uws{row_idx}"
            bf = f"bf{row_idx}"
            ubf = f"ubf{row_idx}"
            lines = []
            for t in range(nt_tiles):
                cond = f"if (nt_tiles > {t}) " if t > 0 else ""
                lines.append(f"{ind}{cond}{{")
                lines.append(f"{ind}    int8 _alo = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_lo[bi][{t} << 6]));")
                lines.append(f"{ind}    int8 _ahi = as_int8(intel_sub_group_block_read8((__local const uint *)&slm_a_hi[bi][{t} << 6]));")
                lines.append(f"{ind}    float8 _dg = intel_sub_group_f16_f16_matrix_mad_k16(_alo, {bf}_lo, (float8)0.0f);")
                lines.append(f"{ind}    _dg = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, {bf}_hi, _dg);")
                lines.append(f"{ind}    {g_acc}{t} = fma(_dg, {ws}, {g_acc}{t});")
                lines.append(f"{ind}    float8 _du = intel_sub_group_f16_f16_matrix_mad_k16(_alo, {ubf}_lo, (float8)0.0f);")
                lines.append(f"{ind}    _du = intel_sub_group_f16_f16_matrix_mad_k16(_ahi, {ubf}_hi, _du);")
                lines.append(f"{ind}    {u_acc}{t} = fma(_du, {uws}, {u_acc}{t});")
                lines.append(f"{ind}}}")
            return "\n".join(lines)

        out.append(render("gemm_q_grouped_gu_silu.tmpl.cl", {
            "KERNEL_NAME": f"gemm_iq4_nl_f16_xmx_grouped_gu_silu_slm{nt}",
            "NT_TOK": str(nt),
            "NT_TILES": str(nt_tiles),
            "NSG": str(cfg["nsg"]),
            "IDX_LIM": str(4 * nt),
            "WG_SIZE": str(cfg["wg_size"]),
            "ACC_DECLS": acc_decls,
            "DPAS_G0": gu_dpas(0),
            "DPAS_G1": gu_dpas(1),
            "EXTRA_PARAMS": "",
            "EXTRA_SETUP": "",
            "WRITE_TILES": write_tiles_gu_silu(nt_tiles),
        }))
        if nt in (8, 16, 32):
            out.append(render("gemm_q_grouped_gu_silu.tmpl.cl", {
                "KERNEL_NAME": f"gemm_iq4_nl_f16_xmx_grouped_gu_situ_slm{nt}",
                "NT_TOK": str(nt),
                "NT_TILES": str(nt_tiles),
                "NSG": str(cfg["nsg"]),
                "IDX_LIM": str(4 * nt),
                "WG_SIZE": str(cfg["wg_size"]),
                "ACC_DECLS": acc_decls,
                "DPAS_G0": gu_dpas(0),
                "DPAS_G1": gu_dpas(1),
                "EXTRA_PARAMS": ",\n    __global const float * restrict pair_scales,\n    float beta, float linear_beta",
                "EXTRA_SETUP": "    const float inv_beta = 1.0f / beta;\n    const float inv_linear_beta = linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f;\n",
                "WRITE_TILES": write_tiles_gu_silu(nt_tiles, "WRITE_GU_SITU_TILE8"),
            }))
    return out


# ---------------------------------------------------------------------------
# 5. ATTN_XMX split-D kernels (d256, d512)
# ---------------------------------------------------------------------------

ATTN_SPLIT_D_SPECS = [
    {
        "KERNEL_NAME": "attn_flash_xmx_d256",
        "D_DIM": "256",
        "D_DIM2": "512",
        "N_DSPLIT": "2",
        "K_SLM_S": "16",
        "V_SLM_D": "32",
        "S_RED_PAIRS": "8",
        "DSPLIT_MASK": "1",
        "DSPLIT_SHIFT": "1",
        "SUM_S0": "s_red[pair_id][0][r][lane] + s_red[pair_id][1][r][lane]",
        "SUM_S1": "s_red[pair_id][0][r][8 + lane] + s_red[pair_id][1][r][8 + lane]",
    },
    {
        "KERNEL_NAME": "attn_flash_xmx_d512",
        "D_DIM": "512",
        "D_DIM2": "1024",
        "N_DSPLIT": "4",
        "K_SLM_S": "32",
        "V_SLM_D": "64",
        "S_RED_PAIRS": "4",
        "DSPLIT_MASK": "3",
        "DSPLIT_SHIFT": "2",
        "SUM_S0": "(s_red[pair_id][0][r][lane] + s_red[pair_id][1][r][lane]) + (s_red[pair_id][2][r][lane] + s_red[pair_id][3][r][lane])",
        "SUM_S1": "(s_red[pair_id][0][r][8 + lane] + s_red[pair_id][1][r][8 + lane]) + (s_red[pair_id][2][r][8 + lane] + s_red[pair_id][3][r][8 + lane])",
    },
]


GEMM_SHARED_MACROS = """
#define SELECT_TASK(wg) \
    __global const uchar *wqs = wqs0; \
    __global const half  *wd  = wd0;  \
    __global float       *y   = y0;   \
    int out_rows = out_rows4.s0, ldy = ldy4.s0, local_wg = (wg); \
    if ((wg) >= wg_end.s0) { \
        if ((wg) < wg_end.s1) { \
            wqs = wqs1; wd = wd1; y = y1; \
            out_rows = out_rows4.s1; ldy = ldy4.s1; local_wg = (wg) - wg_end.s0; \
        } else if ((wg) < wg_end.s2) { \
            wqs = wqs2; wd = wd2; y = y2; \
            out_rows = out_rows4.s2; ldy = ldy4.s2; local_wg = (wg) - wg_end.s1; \
        } else { \
            wqs = wqs3; wd = wd3; y = y3; \
            out_rows = out_rows4.s3; ldy = ldy4.s3; local_wg = (wg) - wg_end.s2; \
        } \
    }

#define WRITE_TILE8(t_base, v0, v1) do { \
    float a0[8] = { (v0).s0, (v0).s1, (v0).s2, (v0).s3, (v0).s4, (v0).s5, (v0).s6, (v0).s7 }; \
    float a1[8] = { (v1).s0, (v1).s1, (v1).s2, (v1).s3, (v1).s4, (v1).s5, (v1).s6, (v1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        __global float *yp = y + (size_t)(tb + (t_base) + m) * ldy; \
        if (row0 < out_rows) yp[row0] = a0[m]; \
        if (valid_g1 && row1 < out_rows) yp[row1] = a1[m]; \
    } \
} while (0)


#define UNPACK_Q4_I8(pk) as_int8((uint8)( \
    (((pk) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u, \
    ((((pk) >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u))

/* Mid-batch kernel (n_tok = 9..16): local_size = 64 (8 subgroups), 128 rows x 16 tokens per WG. */

/* Adaptive 2D workgroup L2 swizzle: remap (wg_t, wg_r) into column stripes of G token-WGs
 * when _n_wg_t >= 8 (n_tok >= 512) and nb >= 192 (K >= 6144), so qa stays in the 8 MiB L2:
 * G=4 at n=512 or nb>320 (2.46-4.91 MiB/pass), G=8 at n>=1024 & nb<=320 (4.91 MiB/pass). */
#define ADAPTIVE_SWIZZLE_WG_T_R(wg_t, wg_r, nb_val) \
    const int _raw_t  = (int)get_group_id(0); \
    const int _raw_r  = (int)get_group_id(1); \
    const int _n_wg_t = (int)get_num_groups(0); \
    if (_n_wg_t >= 8 && (nb_val) >= 192) { \
        const int _G         = (_n_wg_t <= 8 || (nb_val) > 320) ? 4 : 8; \
        const int _n_wg_r    = (int)get_num_groups(1); \
        const int _lin       = _raw_r * _n_wg_t + _raw_t; \
        const int _t_blk     = _lin / (_G * _n_wg_r); \
        const int _rem       = _lin % (_G * _n_wg_r); \
        const int _t_base_wg = _t_blk * _G; \
        const int _g_cur     = (_t_base_wg + _G <= _n_wg_t) ? _G : (_n_wg_t - _t_base_wg); \
        wg_r = _rem / _g_cur; \
        wg_t = _t_base_wg + (_rem % _g_cur); \
    } else { \
        wg_t = _raw_t; \
        wg_r = _raw_r; \
    }

/* Same 2D L2 swizzle for ACT_F16 kernels where axis 0 = row WG, axis 1 = token WG. */
#define ADAPTIVE_SWIZZLE_WG_R_T(wg_r, wg_t, nb_val) \
    const int _raw_r  = (int)get_group_id(0); \
    const int _raw_t  = (int)get_group_id(1); \
    const int _n_wg_t = (int)get_num_groups(1); \
    if (_n_wg_t >= 4) { \
        const int _G         = ((nb_val) > 320) ? 4 : 8; \
        const int _n_wg_r    = (int)get_num_groups(0); \
        const int _lin       = _raw_t * _n_wg_r + _raw_r; \
        const int _t_blk     = _lin / (_G * _n_wg_r); \
        const int _rem       = _lin % (_G * _n_wg_r); \
        const int _t_base_wg = _t_blk * _G; \
        const int _g_cur     = (_t_base_wg + _G <= _n_wg_t) ? _G : (_n_wg_t - _t_base_wg); \
        wg_r = _rem / _g_cur; \
        wg_t = _t_base_wg + (_rem % _g_cur); \
    } else { \
        wg_r = _raw_r; \
        wg_t = _raw_t; \
    }


#define LOAD_F32_SPLIT_SLM(ap_ptr, bi_idx, qoff_idx) do { \
    float8 _f0 = vload8(0, (ap_ptr) +  0), _f1 = vload8(0, (ap_ptr) +  8); \
    float8 _f2 = vload8(0, (ap_ptr) + 16), _f3 = vload8(0, (ap_ptr) + 24); \
    half8 _h0 = convert_half8(_f0), _h1 = convert_half8(_f1); \
    half8 _h2 = convert_half8(_f2), _h3 = convert_half8(_f3); \
    half8 _e0 = convert_half8(_f0 - convert_float8(_h0)); \
    half8 _e1 = convert_half8(_f1 - convert_float8(_h1)); \
    half8 _e2 = convert_half8(_f2 - convert_float8(_h2)); \
    half8 _e3 = convert_half8(_f3 - convert_float8(_h3)); \
    vstore8((uint8)(as_uint4(_h0), as_uint4(_h1)), 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_h2), as_uint4(_h3)), 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e0), as_uint4(_e1)), 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e2), as_uint4(_e3)), 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)

#define LOAD_F32_SPLIT_SLM_SUM(ap_ptr, bi_idx, qoff_idx, ti_idx) do { \
    float8 _f0 = vload8(0, (ap_ptr) +  0), _f1 = vload8(0, (ap_ptr) +  8); \
    float8 _f2 = vload8(0, (ap_ptr) + 16), _f3 = vload8(0, (ap_ptr) + 24); \
    float8 _fs = _f0 + _f1 + _f2 + _f3; \
    slm_asum[(bi_idx)][(ti_idx)] = (_fs.s0 + _fs.s1 + _fs.s2 + _fs.s3) + (_fs.s4 + _fs.s5 + _fs.s6 + _fs.s7); \
    half8 _h0 = convert_half8(_f0), _h1 = convert_half8(_f1); \
    half8 _h2 = convert_half8(_f2), _h3 = convert_half8(_f3); \
    half8 _e0 = convert_half8(_f0 - convert_float8(_h0)); \
    half8 _e1 = convert_half8(_f1 - convert_float8(_h1)); \
    half8 _e2 = convert_half8(_f2 - convert_float8(_h2)); \
    half8 _e3 = convert_half8(_f3 - convert_float8(_h3)); \
    vstore8((uint8)(as_uint4(_h0), as_uint4(_h1)), 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_h2), as_uint4(_h3)), 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e0), as_uint4(_e1)), 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)(as_uint4(_e2), as_uint4(_e3)), 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)

#define ZERO_F32_SPLIT_SLM(bi_idx, qoff_idx) do { \
    vstore8((uint8)0, 0, &slm_ahi_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_ahi_hi[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_alo_lo[(bi_idx)][(qoff_idx)]); \
    vstore8((uint8)0, 0, &slm_alo_hi[(bi_idx)][(qoff_idx)]); \
} while (0)


#define WRITE_GU_SILU_TILE8(t_base, vg0, vg1, vu0, vu1) do { \
    float ag0[8] = { (vg0).s0, (vg0).s1, (vg0).s2, (vg0).s3, (vg0).s4, (vg0).s5, (vg0).s6, (vg0).s7 }; \
    float ag1[8] = { (vg1).s0, (vg1).s1, (vg1).s2, (vg1).s3, (vg1).s4, (vg1).s5, (vg1).s6, (vg1).s7 }; \
    float au0[8] = { (vu0).s0, (vu0).s1, (vu0).s2, (vu0).s3, (vu0).s4, (vu0).s5, (vu0).s6, (vu0).s7 }; \
    float au1[8] = { (vu1).s0, (vu1).s1, (vu1).s2, (vu1).s3, (vu1).s4, (vu1).s5, (vu1).s6, (vu1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        __global half *yp = h_out + (size_t)(tb + (t_base) + m) * ldy; \
        if (row0 < out_rows) yp[row0] = (half)((ag0[m] / (1.0f + native_exp(-ag0[m]))) * au0[m]); \
        if (valid_g1 && row1 < out_rows) yp[row1] = (half)((ag1[m] / (1.0f + native_exp(-ag1[m]))) * au1[m]); \
    } \
} while (0)

#define WRITE_GU_SITU_TILE8(t_base, vg0, vg1, vu0, vu1) do { \
    float ag0[8] = { (vg0).s0, (vg0).s1, (vg0).s2, (vg0).s3, (vg0).s4, (vg0).s5, (vg0).s6, (vg0).s7 }; \
    float ag1[8] = { (vg1).s0, (vg1).s1, (vg1).s2, (vg1).s3, (vg1).s4, (vg1).s5, (vg1).s6, (vg1).s7 }; \
    float au0[8] = { (vu0).s0, (vu0).s1, (vu0).s2, (vu0).s3, (vu0).s4, (vu0).s5, (vu0).s6, (vu0).s7 }; \
    float au1[8] = { (vu1).s0, (vu1).s1, (vu1).s2, (vu1).s3, (vu1).s4, (vu1).s5, (vu1).s6, (vu1).s7 }; \
    for (int m = 0; m < 8 && (t_base) + m < nbt; m++) { \
        const int p = tb + (t_base) + m; \
        const float sc = pair_scales ? pair_scales[p] : 1.0f; \
        __global half *yp = h_out + (size_t)p * ldy; \
        if (row0 < out_rows) { \
            float g = ag0[m] * sc, u = au0[m] * sc; \
            float act = beta * tanh(g * inv_beta) * (1.0f / (1.0f + exp(-g))); \
            if (linear_beta > 0.0f) u = linear_beta * tanh(u * inv_linear_beta); \
            yp[row0] = (half)(act * u); \
        } \
        if (valid_g1 && row1 < out_rows) { \
            float g = ag1[m] * sc, u = au1[m] * sc; \
            float act = beta * tanh(g * inv_beta) * (1.0f / (1.0f + exp(-g))); \
            if (linear_beta > 0.0f) u = linear_beta * tanh(u * inv_linear_beta); \
            yp[row1] = (half)(act * u); \
        } \
    } \
} while (0)

"""

def gen_elementwise_norm() -> str:
    secs = load_sections("elementwise_norm.tmpl.cl")
    out = ["/* AUTO-GENERATED by tools/gen_cl.py — do not edit by hand. */\n"]

    rms_specs = [
        {
            "KERNEL_NAME": "rmsnorm_quant",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": "    __global const float *x, int ldx,\n    __global const float *w,\n    __global uchar *qa_bytes, int qstride_bytes,\n    int n_tok, int E, float eps, __global float *norm_out",
            "EPILOGUE": (
                "    const int nb = E >> 5;\n"
                "    __global uchar *qbase = qa_bytes + (size_t)tok * qstride_bytes;\n"
                "    for (int b = sg_id; b < nb; b += 8) {\n"
                "        int i = (b << 5) + lane * 4;\n"
                "        float4 v = vload4(0, xt + i) * inv_rms * vload4(0, w + i);\n"
                "        if (norm_out) vstore4(v, 0, norm_out + (size_t)tok * E + i);\n"
                "        store_q8_block4(v, lane, qbase + (size_t)b * 40);\n"
                "    }"
            ),
        },
        {
            "KERNEL_NAME": "rmsnorm_to_f16",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": "    __global const float *x, int ldx,\n    __global const float *w,\n    __global half *dst, int ld_dst,\n    int n_tok, int E, float eps",
            "EPILOGUE": (
                "    __global half *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < E; i += 512)\n"
                "        vstore8(convert_half8(vload8(0, xt + i) * inv_rms * vload8(0, w + i)), 0, dt + i);"
            ),
        },
        {
            "KERNEL_NAME": "rmsnorm_to_f32",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": "    __global const float *x, int ldx,\n    __global const float *w,\n    __global float *dst, int ld_dst,\n    int n_tok, int E, float eps",
            "EPILOGUE": (
                "    __global float *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < E; i += 512)\n"
                "        vstore8((vload8(0, xt + i) * inv_rms) * vload8(0, w + i), 0, dt + i);"
            ),
        },
        {
            "KERNEL_NAME": "rmsnorm_f16_had128_q8",
            "SG_SIZE": "16", "WG_VEC8_STEP": "1024", "REDUCE_FN": "reduce_wg_sum128",
            "PARAMS": (
                "    __global const float * restrict x, int ldx,\n"
                "    __global const float * restrict w,\n"
                "    __global half * restrict ha, int ld_ha,\n"
                "    __global uchar * restrict dst_qa, int qstride_bytes,\n"
                "    __global const char * restrict sign,\n"
                "    int n_tok, int E, float eps"
            ),
            "EPILOGUE": (
                "    const int n_blk = E >> 7;\n"
                "    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;\n"
                "    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;\n"
                "    for (int blk = sg_id; blk < n_blk; blk += 8) {\n"
                "        const int col = blk * 128 + lane * 8;\n"
                "        float8 norm = vload8(0, xt + col) * inv_rms * vload8(0, w + col);\n"
                "        if (ht) vstore8(convert_half8(norm), 0, ht + col);\n"
                "        if (sign) norm *= convert_float8(vload8(0, sign + col));\n"
                "        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);\n"
                "    }"
            ),
        },
        {
            "KERNEL_NAME": "rmsnorm_f16_had1024_q8",
            "SG_SIZE": "16", "WG_VEC8_STEP": "1024", "REDUCE_FN": "reduce_wg_sum128",
            "PARAMS": (
                "    __global const float * restrict x, int ldx,\n"
                "    __global const float * restrict w,\n"
                "    __global half * restrict ha, int ld_ha,\n"
                "    __global uchar * restrict dst_qa, int qstride_bytes,\n"
                "    __global const char * restrict sign,\n"
                "    int n_tok, int E, float eps"
            ),
            "EPILOGUE": (
                "    __local float smem_had[1024];\n"
                "    const int n_blk = E >> 10;\n"
                "    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;\n"
                "    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;\n"
                "    for (int b1024 = 0; b1024 < n_blk; b1024++) {\n"
                "        if (b1024 > 0) barrier(CLK_LOCAL_MEM_FENCE);\n"
                "        const int col = b1024 * 1024 + sg_id * 128 + lane * 8;\n"
                "        float8 norm = vload8(0, xt + col) * inv_rms * vload8(0, w + col);\n"
                "        if (ht) vstore8(convert_half8(norm), 0, ht + col);\n"
                "        if (sign) norm *= convert_float8(vload8(0, sign + col));\n"
                "        had1024_sg16_q8_128(norm, smem_had, sg_id, lane, qt + (size_t)b1024 * 1056);\n"
                "    }"
            ),
        },
    ]
    for s in rms_specs:
        out.append(render_str(secs["rmsnorm"], s))

    add_rms_specs = [
        {
            "KERNEL_NAME": "fused_add_rmsnorm_q8",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": (
                "    __global float *x, int ldx,\n"
                "    __global const float *res, int ld_res,\n"
                "    __global const float *post_w,\n"
                "    __global const float *next_w,\n"
                "    __global uchar *qa_bytes, int qstride_bytes,\n"
                "    int n_tok, int E, float eps, float out_scale"
            ),
            "EPILOGUE": (
                "    for (int b = sg_id; b < (E >> 5); b += 8) {\n"
                "        int i = (b << 5) + lane * 4;\n"
                "        float4 v = vload4(0, xt + i) * inv_rms_x * (next_w ? vload4(0, next_w + i) : (float4)1.0f);\n"
                "        store_q8_block4(v, lane, qa_bytes + (size_t)tok * qstride_bytes + (size_t)b * 40);\n"
                "    }"
            ),
        },
        {
            "KERNEL_NAME": "fused_add_rmsnorm_f16",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": (
                "    __global float *x, int ldx,\n"
                "    __global const float *res, int ld_res,\n"
                "    __global const float *post_w,\n"
                "    __global const float *next_w,\n"
                "    __global half *dst, int ld_dst,\n"
                "    int n_tok, int E, float eps, float out_scale"
            ),
            "EPILOGUE": (
                "    __global half *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < E; i += 512)\n"
                "        vstore8(convert_half8(vload8(0, xt + i) * inv_rms_x * vload8(0, next_w + i)), 0, dt + i);"
            ),
        },
        {
            "KERNEL_NAME": "fused_add_rmsnorm_f32",
            "SG_SIZE": "8", "WG_VEC8_STEP": "512", "REDUCE_FN": "reduce_wg_sum64",
            "PARAMS": (
                "    __global float *x, int ldx,\n"
                "    __global const float *res, int ld_res,\n"
                "    __global const float *post_w,\n"
                "    __global const float *next_w,\n"
                "    __global float *dst, int ld_dst,\n"
                "    int n_tok, int E, float eps, float out_scale"
            ),
            "EPILOGUE": (
                "    __global float *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < E; i += 512)\n"
                "        vstore8((vload8(0, xt + i) * inv_rms_x) * vload8(0, next_w + i), 0, dt + i);"
            ),
        },
        {
            "KERNEL_NAME": "fused_add_rmsnorm_f16_had128_q8",
            "SG_SIZE": "16", "WG_VEC8_STEP": "1024", "REDUCE_FN": "reduce_wg_sum128",
            "PARAMS": (
                "    __global float * restrict x, int ldx,\n"
                "    __global const float * restrict res, int ld_res,\n"
                "    __global const float * restrict post_w,\n"
                "    __global const float * restrict next_w,\n"
                "    __global half * restrict ha, int ld_ha,\n"
                "    __global uchar * restrict dst_qa, int qstride_bytes,\n"
                "    __global const char * restrict sign,\n"
                "    int n_tok, int E, float eps, float out_scale"
            ),
            "EPILOGUE": (
                "    const int n_blk = E >> 7;\n"
                "    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;\n"
                "    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;\n"
                "    for (int blk = sg_id; blk < n_blk; blk += 8) {\n"
                "        const int col = blk * 128 + lane * 8;\n"
                "        float8 norm = vload8(0, xt + col) * inv_rms_x * vload8(0, next_w + col);\n"
                "        if (ht) vstore8(convert_half8(norm), 0, ht + col);\n"
                "        if (sign) norm *= convert_float8(vload8(0, sign + col));\n"
                "        had128_sg16_q8_128(norm, lane, qt + (size_t)blk * 132);\n"
                "    }"
            ),
        },
        {
            "KERNEL_NAME": "fused_add_rmsnorm_f16_had1024_q8",
            "SG_SIZE": "16", "WG_VEC8_STEP": "1024", "REDUCE_FN": "reduce_wg_sum128",
            "PARAMS": (
                "    __global float * restrict x, int ldx,\n"
                "    __global const float * restrict res, int ld_res,\n"
                "    __global const float * restrict post_w,\n"
                "    __global const float * restrict next_w,\n"
                "    __global half * restrict ha, int ld_ha,\n"
                "    __global uchar * restrict dst_qa, int qstride_bytes,\n"
                "    __global const char * restrict sign,\n"
                "    int n_tok, int E, float eps, float out_scale"
            ),
            "EPILOGUE": (
                "    __local float smem_had[1024];\n"
                "    const int n_blk = E >> 10;\n"
                "    __global half *ht = ha ? (ha + (size_t)tok * ld_ha) : 0;\n"
                "    __global uchar *qt = dst_qa + (size_t)tok * qstride_bytes;\n"
                "    for (int b1024 = 0; b1024 < n_blk; b1024++) {\n"
                "        if (b1024 > 0) barrier(CLK_LOCAL_MEM_FENCE);\n"
                "        const int col = b1024 * 1024 + sg_id * 128 + lane * 8;\n"
                "        float8 norm = vload8(0, xt + col) * inv_rms_x * vload8(0, next_w + col);\n"
                "        if (ht) vstore8(convert_half8(norm), 0, ht + col);\n"
                "        if (sign) norm *= convert_float8(vload8(0, sign + col));\n"
                "        had1024_sg16_q8_128(norm, smem_had, sg_id, lane, qt + (size_t)b1024 * 1056);\n"
                "    }"
            ),
        },
    ]
    for s in add_rms_specs:
        out.append(render_str(secs["fused_add_rmsnorm"], s))

    silu_specs = [
        {
            "ATTR": "__attribute__((intel_reqd_sub_group_size(8)))",
            "KERNEL_NAME": "silu_mul_quant",
            "DST_PARAM": "    __global uchar *qa_bytes,   int qstride_bytes,",
            "BODY": (
                "    const int sg_id = get_sub_group_id();\n"
                "    const int lane  = get_sub_group_local_id();\n"
                "    __global uchar *qbase = qa_bytes + (size_t)tok * qstride_bytes;\n"
                "    const int nb = FF >> 5;\n"
                "    for (int b = sg_id; b < nb; b += 8) {\n"
                "        int i = (b << 5) + lane * 4;\n"
                "        store_q8_block4(act_mul4(vload4(0, gt + i), vload4(0, ut + i), act_type), lane, qbase + (size_t)b * 40);\n"
                "    }"
            ),
        },
        {
            "ATTR": "", "KERNEL_NAME": "silu_mul_to_f16",
            "DST_PARAM": "    __global half *dst,         int ld_dst,",
            "BODY": (
                "    const int lid = (int)get_local_id(0);\n"
                "    __global half *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < FF; i += 512)\n"
                "        vstore8(convert_half8(act_mul8(vload8(0, gt + i), vload8(0, ut + i), act_type)), 0, dt + i);"
            ),
        },
        {
            "ATTR": "", "KERNEL_NAME": "silu_mul_to_f32",
            "DST_PARAM": "    __global float *dst,        int ld_dst,",
            "BODY": (
                "    const int lid = (int)get_local_id(0);\n"
                "    __global float *dt = dst + (size_t)tok * ld_dst;\n"
                "    for (int i = lid * 8; i < FF; i += 512)\n"
                "        vstore8(act_mul8(vload8(0, gt + i), vload8(0, ut + i), act_type), 0, dt + i);"
            ),
        },
    ]
    for s in silu_specs:
        out.append(render_str(secs["silu_mul"], s))

    for elem_t in ("half", "float"):
        suf = "f16" if elem_t == "half" else "f32"
        out.append(render_str(secs["hadamard"], {"KERNEL_NAME": f"hadamard_{suf}", "ELEM_T": elem_t}))

    return "\n".join(out)


def main() -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    gemm_parts = [
        "/* AUTO-GENERATED by tools/gen_cl.py — do not edit by hand. */\n\n" + GEMM_SHARED_MACROS + "\n",
        *gen_act_q8(),
        *gen_act_f16(),
        *gen_act_f32(),
        *gen_grouped_gu_silu(),
    ]
    (GEN_DIR / "gemm_q.cl").write_text("\n".join(gemm_parts))

    split_d_code = "\n".join(render("attn_xmx_split_d.tmpl.cl", s) for s in ATTN_SPLIT_D_SPECS)
    attn_code = (
        "/* AUTO-GENERATED by tools/gen_cl.py — do not edit by hand. */\n"
        + render("attn_xmx.tmpl.cl", {"ATTN_SPLIT_D_KERNELS": split_d_code})
    )
    (GEN_DIR / "attn_xmx.cl").write_text(attn_code)
    (GEN_DIR / "elementwise_norm.cl").write_text(gen_elementwise_norm())


if __name__ == "__main__":
    main()
