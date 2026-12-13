/* Ultra-fast C feature extractor for CRForge VectorBattle Schema v4 observations.
 * Produces 100% FAIR actor tensors identical to the NullsAI live Python extractor,
 * plus training-only CTDE privileged critic features and conservation potentials.
 *
 * Compile: gcc -O3 -march=native -shared -fPIC fast_obs.c -o libfast_obs.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#define ROWS 32
#define COLS 18
#define TILES 576
#define C_BOARD 28
#define N_ENT 32
#define F_ENT 40
#define STAT_DIM 24
#define F_HAND 30
#define F_GLOBAL 64
#define F_PRIV 32

typedef struct {
    int32_t seat_ints;
    int32_t header_ints;
    int32_t entity_ints;
    int32_t max_entities;
    int32_t mask_ints;
    int32_t decision_ticks;
    int32_t vocab_size;

    /* Header field offsets */
    int32_t h_tick;
    int32_t h_elixir;
    int32_t h_elixir_reserved;
    int32_t h_enemy_elixir;
    int32_t h_crowns;
    int32_t h_crowns_enemy;
    int32_t h_hand_card;
    int32_t h_hand_cost;
    int32_t h_hand_pending;
    int32_t h_next_card;
    int32_t h_enemy_seen;
    int32_t h_enemy_seen_len;
    int32_t h_own_king_hp;
    int32_t h_own_king_max_hp;
    int32_t h_own_left_hp;
    int32_t h_own_left_max_hp;
    int32_t h_own_right_hp;
    int32_t h_own_right_max_hp;
    int32_t h_enemy_king_hp;
    int32_t h_enemy_king_max_hp;
    int32_t h_enemy_left_hp;
    int32_t h_enemy_left_max_hp;
    int32_t h_enemy_right_hp;
    int32_t h_enemy_right_max_hp;
    int32_t h_entity_count;
    int32_t h_pending_count;
    int32_t h_pending_card;
    int32_t h_pending_x;
    int32_t h_pending_y;
    int32_t h_pending_rows;

    /* Entity field offsets */
    int32_t e_kind;
    int32_t e_side;
    int32_t e_row;
    int32_t e_x;
    int32_t e_y;
    int32_t e_hp;
    int32_t e_max_hp;
    int32_t e_shield;
    int32_t e_flags;
    int32_t e_dx;
    int32_t e_dy;

    /* Codes & flag bits */
    int32_t kind_character;
    int32_t kind_tower;
    int32_t kind_projectile;
    int32_t kind_area;
    int32_t flag_alive;
    int32_t flag_hidden;
    int32_t flag_invisible;
    int32_t flag_underground;
    int32_t flag_air;
    int32_t flag_building;
} SchemaOffsets;

static inline float clipf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline int32_t clampi(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void fill_tower_footprint(
    float* board_ch, int r0, int r1, int c0, int c1, float val
) {
    for (int r = r0; r <= r1; ++r) {
        int base = r * COLS;
        for (int c = c0; c <= c1; ++c) {
            board_ch[base + c] = val;
        }
    }
}

typedef struct {
    int32_t idx;
    float prio;
} EntCand;

/* Extract a batch of N seat observations into preallocated numpy arrays.
 * obs_batch:     [N, seat_ints] int32 (contiguous)
 * opp_obs_batch: [N, seat_ints] int32 (contiguous, or NULL if inference-only)
 * mask_batch:    [N, mask_ints] uint8/bool (contiguous)
 */
void extract_batch(
    int32_t N,
    const int32_t* obs_batch,
    const int32_t* opp_obs_batch,
    const uint8_t* mask_batch,
    const SchemaOffsets* cfg,
    const float* stat_table,     /* [vocab_size, 24] */
    const int32_t* canon_ids,    /* [vocab_size] */
    const float* unit_costs,     /* [vocab_size] */
    const float* spell_tdmg,     /* [vocab_size] */
    float* out_board,            /* [N, 28, 32, 18] */
    float* out_entities,         /* [N, 32, 40] */
    int64_t* out_entity_ids,     /* [N, 32] */
    uint8_t* out_entity_mask,    /* [N, 32] */
    float* out_hand_feats,       /* [N, 5, 30] */
    int64_t* out_hand_ids,       /* [N, 5] */
    float* out_globals,          /* [N, 64] */
    float* out_critic_priv,      /* [N, 32] (may be NULL) */
    float* out_potentials,       /* [N, 3]  (may be NULL) */
    uint8_t* out_slot_mask       /* [N, 5]  (WAIT + 4 slots) */
) {
    const int32_t seat_ints = cfg->seat_ints;
    const int32_t header_ints = cfg->header_ints;
    const int32_t entity_ints = cfg->entity_ints;
    const int32_t max_ent = cfg->max_entities;
    const int32_t mask_ints = cfg->mask_ints;
    const int32_t V = cfg->vocab_size;
    const float inv_dt = 1.0f / (float)(cfg->decision_ticks > 0 ? cfg->decision_ticks : 10);
    const int32_t hide_mask = cfg->flag_hidden | cfg->flag_invisible | cfg->flag_underground;

    static const float zero_stat[STAT_DIM] = {0.0f};

    for (int32_t n = 0; n < N; ++n) {
        const int32_t* obs = obs_batch + (size_t)n * seat_ints;
        const uint8_t* msk = mask_batch + (size_t)n * mask_ints;

        float* board = out_board + (size_t)n * C_BOARD * TILES;
        float* ents = out_entities + (size_t)n * N_ENT * F_ENT;
        int64_t* ent_ids = out_entity_ids + (size_t)n * N_ENT;
        uint8_t* ent_msk = out_entity_mask + (size_t)n * N_ENT;
        float* hfeat = out_hand_feats + (size_t)n * 5 * F_HAND;
        int64_t* hids = out_hand_ids + (size_t)n * 5;
        float* glob = out_globals + (size_t)n * F_GLOBAL;
        uint8_t* smask = out_slot_mask + (size_t)n * 5;

        memset(board, 0, sizeof(float) * C_BOARD * TILES);
        memset(ents, 0, sizeof(float) * N_ENT * F_ENT);
        memset(ent_ids, 0, sizeof(int64_t) * N_ENT);
        memset(ent_msk, 0, sizeof(uint8_t) * N_ENT);
        memset(hfeat, 0, sizeof(float) * 5 * F_HAND);
        memset(hids, 0, sizeof(int64_t) * 5);
        memset(glob, 0, sizeof(float) * F_GLOBAL);

        /* ---- 1. Header scalars & Towers ---- */
        int32_t tick = obs[cfg->h_tick];
        float own_elixir = (float)obs[cfg->h_elixir] * 1e-4f;
        float res_elixir = (float)obs[cfg->h_elixir_reserved] * 1e-4f;
        float eff_elixir = own_elixir - res_elixir;
        if (eff_elixir < 0.0f) eff_elixir = 0.0f;
        float est_enemy_elixir = (float)obs[cfg->h_enemy_elixir] * 1e-4f;
        if (est_enemy_elixir < 0.0f) est_enemy_elixir = 5.0f;
        int32_t own_crowns = obs[cfg->h_crowns];
        int32_t enemy_crowns = obs[cfg->h_crowns_enemy];
        int32_t pend_cnt = obs[cfg->h_pending_count];

        float t_hp[6], t_max[6], t_rat[6];
        t_hp[0] = (float)(obs[cfg->h_own_king_hp] > 0 ? obs[cfg->h_own_king_hp] : 0);
        t_max[0] = (float)(obs[cfg->h_own_king_max_hp] > 1 ? obs[cfg->h_own_king_max_hp] : 4824);
        t_hp[1] = (float)(obs[cfg->h_own_left_hp] > 0 ? obs[cfg->h_own_left_hp] : 0);
        t_max[1] = (float)(obs[cfg->h_own_left_max_hp] > 1 ? obs[cfg->h_own_left_max_hp] : 3052);
        t_hp[2] = (float)(obs[cfg->h_own_right_hp] > 0 ? obs[cfg->h_own_right_hp] : 0);
        t_max[2] = (float)(obs[cfg->h_own_right_max_hp] > 1 ? obs[cfg->h_own_right_max_hp] : 3052);
        t_hp[3] = (float)(obs[cfg->h_enemy_king_hp] > 0 ? obs[cfg->h_enemy_king_hp] : 0);
        t_max[3] = (float)(obs[cfg->h_enemy_king_max_hp] > 1 ? obs[cfg->h_enemy_king_max_hp] : 4824);
        t_hp[4] = (float)(obs[cfg->h_enemy_left_hp] > 0 ? obs[cfg->h_enemy_left_hp] : 0);
        t_max[4] = (float)(obs[cfg->h_enemy_left_max_hp] > 1 ? obs[cfg->h_enemy_left_max_hp] : 3052);
        t_hp[5] = (float)(obs[cfg->h_enemy_right_hp] > 0 ? obs[cfg->h_enemy_right_hp] : 0);
        t_max[5] = (float)(obs[cfg->h_enemy_right_max_hp] > 1 ? obs[cfg->h_enemy_right_max_hp] : 3052);
        for (int k = 0; k < 6; ++k) {
            t_rat[k] = clipf(t_hp[k] / t_max[k], 0.0f, 1.0f);
        }

        /* Tower footprints on board channels 20 & 21 */
        if (t_hp[0] > 0.0f) fill_tower_footprint(board + 20 * TILES, 1, 4, 7, 10, t_rat[0]);
        if (t_hp[1] > 0.0f) fill_tower_footprint(board + 20 * TILES, 5, 7, 2, 4, t_rat[1]);
        if (t_hp[2] > 0.0f) fill_tower_footprint(board + 20 * TILES, 5, 7, 13, 15, t_rat[2]);
        if (t_hp[3] > 0.0f) fill_tower_footprint(board + 21 * TILES, 27, 30, 7, 10, t_rat[3]);
        if (t_hp[4] > 0.0f) fill_tower_footprint(board + 21 * TILES, 24, 26, 2, 4, t_rat[4]);
        if (t_hp[5] > 0.0f) fill_tower_footprint(board + 21 * TILES, 24, 26, 13, 15, t_rat[5]);

        /* Pending own plays on board channel 22 */
        int32_t pc_lim = pend_cnt < cfg->h_pending_rows ? pend_cnt : cfg->h_pending_rows;
        for (int32_t p = 0; p < pc_lim; ++p) {
            int32_t px = obs[cfg->h_pending_x + p];
            int32_t py = obs[cfg->h_pending_y + p];
            if (px >= 0 && py >= 0) {
                int32_t col = clampi(px / 1000, 0, COLS - 1);
                int32_t row = clampi(py / 1000, 0, ROWS - 1);
                board[22 * TILES + row * COLS + col] = 1.0f;
            }
        }

        /* Static geometry channels 25, 26, 27 */
        int enemy_left_dead = (t_hp[4] <= 0.0f);
        int enemy_right_dead = (t_hp[5] <= 0.0f);
        for (int r = 0; r < ROWS; ++r) {
            float y_norm = (float)r / 31.0f;
            int base = r * COLS;
            for (int c = 0; c < COLS; ++c) {
                board[25 * TILES + base + c] = y_norm;
                board[26 * TILES + base + c] = fabsf((float)c - 8.5f) / 8.5f;
                float legal_area = 0.0f;
                if (r <= 14) {
                    legal_area = 1.0f;
                } else if (r >= 15 && r <= 19) {
                    if (enemy_left_dead && c <= 8) legal_area = 1.0f;
                    if (enemy_right_dead && c >= 9) legal_area = 1.0f;
                }
                board[27 * TILES + base + c] = legal_area;
            }
        }

        /* ---- 2. Hand & Next Card + Slot Mask + Lethal Spell Check ---- */
        smask[0] = 1; /* WAIT is always legal */
        float max_affordable_spell_tdmg = 0.0f;
        for (int s = 0; s < 4; ++s) {
            int32_t cid = obs[cfg->h_hand_card + s];
            float cost = (float)obs[cfg->h_hand_cost + s];
            int32_t is_pend = obs[cfg->h_hand_pending + s] != 0 ? 1 : 0;
            const uint8_t* slot_tiles = msk + 1 + s * TILES;
            uint8_t has_legal = 0;
            for (int t = 0; t < TILES; ++t) {
                if (slot_tiles[t]) {
                    has_legal = 1;
                    break;
                }
            }
            smask[1 + s] = has_legal;
            float* hf = hfeat + s * F_HAND;
            if (cid >= 0 && cid < V) {
                memcpy(hf, stat_table + (size_t)cid * STAT_DIM, sizeof(float) * STAT_DIM);
                hids[s] = (int64_t)canon_ids[cid];
                if (has_legal && eff_elixir >= cost && spell_tdmg[cid] > max_affordable_spell_tdmg) {
                    max_affordable_spell_tdmg = spell_tdmg[cid];
                }
            }
            hf[24] = clipf(cost * 0.1f, 0.0f, 1.0f);
            hf[25] = (eff_elixir >= cost && !is_pend) ? 1.0f : 0.0f;
            hf[26] = (float)is_pend;
            hf[27] = (float)has_legal;
            hf[28] = 0.0f;
            hf[29] = clipf((eff_elixir - cost) * 0.1f, -1.0f, 1.0f);
        }
        /* Next card (slot 4) */
        {
            int32_t ncid = obs[cfg->h_next_card];
            float* hf = hfeat + 4 * F_HAND;
            if (ncid >= 0 && ncid < V) {
                memcpy(hf, stat_table + (size_t)ncid * STAT_DIM, sizeof(float) * STAT_DIM);
                hids[4] = (int64_t)canon_ids[ncid];
                hf[24] = hf[0]; /* cost/10 from static stats */
            }
            hf[28] = 1.0f; /* is_next_card flag */
        }

        /* ---- 3. Entities -> Board Splat + Top-32 Entity Tokens + Economy ---- */
        int32_t ecount = obs[cfg->h_entity_count];
        if (ecount > max_ent) ecount = max_ent;
        const int32_t* ebase = obs + header_ints;

        /* Tile count accumulator for mean hp_ratio */
        float tile_cnt[2 * TILES];
        memset(tile_cnt, 0, sizeof(tile_cnt));

        EntCand cands[256];
        int32_t ncands = 0;

        float enemy_own_l_hp = 0.0f, enemy_own_r_hp = 0.0f;
        float enemy_own_l_air = 0.0f, enemy_own_r_air = 0.0f;
        int any_enemy_own_half = 0;
        float own_board_val = 0.0f, enemy_board_val = 0.0f;

        for (int32_t i = 0; i < ecount; ++i) {
            const int32_t* er = ebase + (size_t)i * entity_ints;
            int32_t kind = er[cfg->e_kind];
            int32_t side = er[cfg->e_side];
            int32_t flags = er[cfg->e_flags];
            if (side != 0 && side != 1) continue;
            if (kind == cfg->kind_tower) continue;

            int is_char = (kind == cfg->kind_character);
            int is_pa = (kind == cfg->kind_projectile || kind == cfg->kind_area);
            if (!is_char && !is_pa) continue;
            if (is_char) {
                if ((flags & cfg->flag_alive) == 0) continue;
                if ((flags & hide_mask) != 0) continue;
            }
            int32_t x = er[cfg->e_x];
            int32_t y = er[cfg->e_y];
            if (x < 0 || y < 0 || x >= 18000 || y >= 32000) continue;

            int32_t row_id = er[cfg->e_row];
            const float* st = (row_id >= 0 && row_id < V) ? (stat_table + (size_t)row_id * STAT_DIM) : zero_stat;

            int32_t col = clampi(x / 1000, 0, COLS - 1);
            int32_t row = clampi(y / 1000, 0, ROWS - 1);
            int32_t tile_idx = row * COLS + col;

            if (is_pa) {
                int ch = (side == 1) ? 23 : 24;
                board[ch * TILES + tile_idx] = clipf(board[ch * TILES + tile_idx] + 1.0f, 0.0f, 3.0f);
                if (ncands < 256) {
                    float pr = (side == 1 && y < 16000) ? (85000.0f - (float)y) : 10000.0f;
                    cands[ncands].idx = i;
                    cands[ncands].prio = pr;
                    ncands++;
                }
                continue;
            }

            /* Character / Building */
            int32_t raw_hp = er[cfg->e_hp];
            int32_t raw_max = er[cfg->e_max_hp];
            int32_t raw_sh = er[cfg->e_shield];
            float max_hp = (raw_max > 0) ? (float)raw_max : expm1f(st[8] * 9.0f);
            if (max_hp < 1.0f) max_hp = 1.0f;
            float hp = (raw_hp >= 0) ? (float)raw_hp : max_hp;
            float shield = (raw_sh > 0) ? (float)raw_sh : 0.0f;
            float total_hp = hp + shield;
            float hp_rat = clipf(hp / max_hp, 0.0f, 1.0f);

            int is_air = ((flags & cfg->flag_air) != 0) || (st[4] > 0.5f);
            int is_bldg = ((flags & cfg->flag_building) != 0) || (st[2] > 0.5f);
            float dps = expm1f(st[9] * 7.0f);

            int base_ch = side * 10;
            tile_cnt[side * TILES + tile_idx] += 1.0f;
            board[(base_ch + 1) * TILES + tile_idx] += total_hp / 3000.0f;
            board[(base_ch + 2) * TILES + tile_idx] += hp_rat;
            if (!is_air && st[6] > 0.5f) {
                board[(base_ch + 3) * TILES + tile_idx] += dps / 400.0f;
            }
            if (is_air) {
                board[(base_ch + 4) * TILES + tile_idx] += total_hp / 2000.0f;
            }
            if (is_bldg) {
                board[(base_ch + 5) * TILES + tile_idx] += total_hp / 2000.0f;
            }
            if (st[5] > 0.5f) {
                board[(base_ch + 6) * TILES + tile_idx] += total_hp / 3000.0f;
            }
            if (st[15] > 0.5f) {
                board[(base_ch + 7) * TILES + tile_idx] += dps / 300.0f;
            }
            if (st[7] > 0.5f) {
                board[(base_ch + 8) * TILES + tile_idx] += dps / 400.0f;
            }
            if (st[12] >= (2.5f / 12.0f)) {
                board[(base_ch + 9) * TILES + tile_idx] += dps / 400.0f;
            }

            /* Lane pressure & Economy conservation value */
            float ucost = (row_id >= 0 && row_id < V) ? unit_costs[row_id] : 1.5f;
            float uval = ucost * (0.25f + 0.75f * hp_rat);
            if (side == 0) {
                own_board_val += uval;
            } else {
                enemy_board_val += uval;
                if (y < 16500) {
                    any_enemy_own_half = 1;
                    if (x < 9000) {
                        enemy_own_l_hp += total_hp;
                        if (is_air) enemy_own_l_air += total_hp;
                    } else {
                        enemy_own_r_hp += total_hp;
                        if (is_air) enemy_own_r_air += total_hp;
                    }
                }
            }

            if (ncands < 256) {
                float pr;
                if (side == 1) {
                    pr = (y < 16000) ? (100000.0f - (float)y) : (60000.0f - (float)y);
                } else {
                    pr = 30000.0f + (float)y;
                }
                cands[ncands].idx = i;
                cands[ncands].prio = pr;
                ncands++;
            }
        }

        /* Finalize board counts & clips */
        for (int side = 0; side < 2; ++side) {
            int base_ch = side * 10;
            const float* cnts = tile_cnt + side * TILES;
            for (int t = 0; t < TILES; ++t) {
                float c = cnts[t];
                if (c > 0.0f) {
                    board[(base_ch + 0) * TILES + t] = log1pf(c) * 0.5f;
                    board[(base_ch + 1) * TILES + t] = clipf(board[(base_ch + 1) * TILES + t], 0.0f, 3.0f);
                    board[(base_ch + 2) * TILES + t] = board[(base_ch + 2) * TILES + t] / c;
                    for (int ch = 3; ch <= 9; ++ch) {
                        board[(base_ch + ch) * TILES + t] = clipf(board[(base_ch + ch) * TILES + t], 0.0f, 3.0f);
                    }
                }
            }
        }

        /* Select top N_ENT entities by priority (partial selection sort: N_ENT=32 is tiny) */
        int32_t take = ncands < N_ENT ? ncands : N_ENT;
        for (int32_t k = 0; k < take; ++k) {
            int32_t best = k;
            for (int32_t j = k + 1; j < ncands; ++j) {
                if (cands[j].prio > cands[best].prio) best = j;
            }
            if (best != k) {
                EntCand tmp = cands[k];
                cands[k] = cands[best];
                cands[best] = tmp;
            }
            const int32_t* er = ebase + (size_t)cands[k].idx * entity_ints;
            int32_t kind = er[cfg->e_kind];
            int32_t side = er[cfg->e_side];
            int32_t flags = er[cfg->e_flags];
            int32_t row_id = er[cfg->e_row];
            const float* st = (row_id >= 0 && row_id < V) ? (stat_table + (size_t)row_id * STAT_DIM) : zero_stat;

            float x = (float)er[cfg->e_x];
            float y = (float)er[cfg->e_y];
            float vx = (float)er[cfg->e_dx] * inv_dt;
            float vy = (float)er[cfg->e_dy] * inv_dt;

            int is_pa = (kind == cfg->kind_projectile || kind == cfg->kind_area);
            float hp = 0.0f, hp_rat = 0.0f, shield = 0.0f;
            if (!is_pa) {
                int32_t raw_hp = er[cfg->e_hp];
                int32_t raw_max = er[cfg->e_max_hp];
                int32_t raw_sh = er[cfg->e_shield];
                float max_hp = (raw_max > 0) ? (float)raw_max : expm1f(st[8] * 9.0f);
                if (max_hp < 1.0f) max_hp = 1.0f;
                hp = (raw_hp >= 0) ? (float)raw_hp : max_hp;
                shield = (raw_sh > 0) ? (float)raw_sh : 0.0f;
                hp_rat = clipf(hp / max_hp, 0.0f, 1.0f);
            }

            float* ef = ents + (size_t)k * F_ENT;
            ef[0] = (float)side;
            ef[1] = x / 18000.0f;
            ef[2] = y / 32000.0f;
            ef[3] = fabsf(x - 9000.0f) / 9000.0f;
            ef[4] = clipf(vx / 120.0f, -2.0f, 2.0f);
            ef[5] = clipf(vy / 120.0f, -2.0f, 2.0f);
            ef[6] = clipf((hp + shield) / 4000.0f, 0.0f, 3.0f);
            ef[7] = hp_rat;
            ef[8] = clipf(shield / 1000.0f, 0.0f, 2.0f);
            ef[9]  = hypotf(x - 3500.0f,  y - 6500.0f)  / 32000.0f;
            ef[10] = hypotf(x - 14500.0f, y - 6500.0f)  / 32000.0f;
            ef[11] = hypotf(x - 3500.0f,  y - 25500.0f) / 32000.0f;
            ef[12] = hypotf(x - 14500.0f, y - 25500.0f) / 32000.0f;
            ef[13] = (y < 16000.0f) ? 1.0f : 0.0f;
            ef[14] = is_pa ? 1.0f : 0.0f;
            ef[15] = (!is_pa && ((flags & cfg->flag_air) != 0 || st[4] > 0.5f)) ? 1.0f : 0.0f;
            if (!is_pa) {
                memcpy(ef + 16, st, sizeof(float) * STAT_DIM);
                ent_ids[k] = (row_id >= 0 && row_id < V) ? (int64_t)canon_ids[row_id] : 0;
            } else {
                ent_ids[k] = 0;
            }
            ent_msk[k] = 1;
        }

        /* ---- 4. Global Scalar State (64 floats) ---- */
        float elixir_mult = (tick < 2400) ? 1.0f : ((tick < 4800) ? 2.0f : 3.0f);
        glob[0] = clipf(own_elixir * 0.1f, 0.0f, 1.0f);
        glob[1] = clipf(eff_elixir * 0.1f, 0.0f, 1.0f);
        glob[2] = clipf(est_enemy_elixir * 0.1f, 0.0f, 1.0f);
        glob[3] = clipf((eff_elixir - est_enemy_elixir) * 0.1f, -1.0f, 1.0f);
        glob[4] = clipf((float)pend_cnt * 0.25f, 0.0f, 1.0f);

        glob[5] = clipf((float)tick / 6000.0f, 0.0f, 1.5f);
        glob[6] = clipf((3600.0f - (float)tick) / 3600.0f, 0.0f, 1.0f);
        glob[7] = (tick >= 3600) ? 1.0f : 0.0f;
        glob[8] = elixir_mult / 3.0f;
        glob[9] = (tick >= 2400) ? 1.0f : 0.0f;
        glob[10] = (tick >= 4800) ? 1.0f : 0.0f;

        glob[11] = (float)own_crowns / 3.0f;
        glob[12] = (float)enemy_crowns / 3.0f;
        glob[13] = (float)(own_crowns - enemy_crowns) / 3.0f;

        for (int k = 0; k < 6; ++k) {
            glob[14 + k * 3 + 0] = t_rat[k];
            glob[14 + k * 3 + 1] = (t_hp[k] > 0.0f) ? 1.0f : 0.0f;
            glob[14 + k * 3 + 2] = log1pf(t_hp[k]) / 9.0f;
        }

        glob[32] = (t_hp[4] > 0.0f && t_hp[4] <= max_affordable_spell_tdmg) ? 1.0f : 0.0f;
        glob[33] = (t_hp[5] > 0.0f && t_hp[5] <= max_affordable_spell_tdmg) ? 1.0f : 0.0f;
        glob[34] = (t_hp[3] > 0.0f && t_hp[3] <= max_affordable_spell_tdmg) ? 1.0f : 0.0f;
        glob[35] = (float)any_enemy_own_half;

        glob[36] = clipf(enemy_own_l_hp / 4000.0f, 0.0f, 3.0f);
        glob[37] = clipf(enemy_own_r_hp / 4000.0f, 0.0f, 3.0f);
        glob[38] = clipf(enemy_own_l_air / 2000.0f, 0.0f, 3.0f);
        glob[39] = clipf(enemy_own_r_air / 2000.0f, 0.0f, 3.0f);

        /* Mean 24-dim combat profile of publicly revealed enemy cards */
        int seen_cnt = 0;
        for (int s = 0; s < cfg->h_enemy_seen_len; ++s) {
            int32_t scid = obs[cfg->h_enemy_seen + s];
            if (scid >= 0 && scid < V) {
                const float* st = stat_table + (size_t)scid * STAT_DIM;
                for (int d = 0; d < STAT_DIM; ++d) glob[40 + d] += st[d];
                seen_cnt++;
            }
        }
        if (seen_cnt > 0) {
            float inv_s = 1.0f / (float)seen_cnt;
            for (int d = 0; d < STAT_DIM; ++d) glob[40 + d] *= inv_s;
        }

        /* ---- 5. Training-only Privileged Critic Features & Potentials ---- */
        float true_enemy_elixir = est_enemy_elixir;
        if (opp_obs_batch != NULL) {
            const int32_t* opp = opp_obs_batch + (size_t)n * seat_ints;
            true_enemy_elixir = (float)opp[cfg->h_elixir] * 1e-4f;
            float opp_res = (float)opp[cfg->h_elixir_reserved] * 1e-4f;
            float opp_eff = true_enemy_elixir - opp_res;
            if (opp_eff < 0.0f) opp_eff = 0.0f;

            if (out_critic_priv != NULL) {
                float* priv = out_critic_priv + (size_t)n * F_PRIV;
                memset(priv, 0, sizeof(float) * F_PRIV);
                priv[0] = clipf(true_enemy_elixir * 0.1f, 0.0f, 1.0f);
                priv[1] = clipf(opp_eff * 0.1f, 0.0f, 1.0f);
                priv[2] = clipf((eff_elixir - opp_eff) * 0.1f, -1.0f, 1.0f);
                priv[3] = clipf((float)opp[cfg->h_pending_count] * 0.25f, 0.0f, 1.0f);
                float hcost_sum = 0.0f;
                int hcnt = 0;
                for (int s = 0; s < 4; ++s) {
                    int32_t cid = opp[cfg->h_hand_card + s];
                    float c = (float)opp[cfg->h_hand_cost + s];
                    hcost_sum += c;
                    if (cid >= 0 && cid < V) {
                        const float* st = stat_table + (size_t)cid * STAT_DIM;
                        if (st[2] > 0.5f && opp_eff >= c) priv[4] = 1.0f; /* building */
                        if (st[3] > 0.5f && opp_eff >= c) priv[5] = 1.0f; /* spell */
                        if (st[5] > 0.5f && opp_eff >= c) priv[6] = 1.0f; /* wincon */
                        for (int d = 0; d < STAT_DIM; ++d) priv[8 + d] += st[d];
                        hcnt++;
                    }
                }
                priv[7] = (hcost_sum * 0.25f) * 0.1f;
                if (hcnt > 0) {
                    float inv_h = 1.0f / (float)hcnt;
                    for (int d = 0; d < STAT_DIM; ++d) priv[8 + d] *= inv_h;
                }
            }
        } else if (out_critic_priv != NULL) {
            memset(out_critic_priv + (size_t)n * F_PRIV, 0, sizeof(float) * F_PRIV);
        }

        if (out_potentials != NULL) {
            float* pot = out_potentials + (size_t)n * 3;
            float own_min_p = t_rat[1] < t_rat[2] ? t_rat[1] : t_rat[2];
            float ene_min_p = t_rat[4] < t_rat[5] ? t_rat[4] : t_rat[5];
            /* Potential 0: Tower + Weakest Princess + Crown Balance */
            pot[0] = 1.0f * ((t_rat[1] + t_rat[2]) - (t_rat[4] + t_rat[5]))
                   + 0.6f * (own_min_p - ene_min_p)
                   + 0.8f * (t_rat[0] - t_rat[3])
                   + 0.6f * (float)(own_crowns - enemy_crowns);
            /* Potential 1: Economy Conservation (elixir + alive board elixir worth) */
            float econ_diff = (own_elixir + own_board_val) - (true_enemy_elixir + enemy_board_val);
            pot[1] = clipf(econ_diff / 15.0f, -1.5f, 1.5f);
            /* Potential 2: Leak indicator */
            pot[2] = (own_elixir >= 9.95f && tick >= 100) ? 1.0f : 0.0f;
        }
    }
}
