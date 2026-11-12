#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// Amino acid mapping: standard 20 AAs + ambiguous B/Z/J/U/O/X
static int aa_to_idx(char c) {
    switch (toupper((unsigned char)c)) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        case 'B': return 3;  // D/N -> D
        case 'Z': return 6;  // E/Q -> E
        case 'J': return 10; // I/L -> L
        case 'U': return 4;  // Selenocysteine -> C
        case 'O': return 11; // Pyrrolysine -> K
        default: return 20;  // X / unknown
    }
}

// Gonnet 250 matrix (21x21, in 10*log10 units)
// Order: A R N D C Q E G H I L K M F P S T W Y V X
static const float GONNET[21][21] = {
    { 2.4f, -0.6f, -0.3f, -0.3f,  0.5f, -0.2f,  0.0f,  0.5f, -0.8f, -0.8f, -1.2f, -0.4f, -0.7f, -2.3f,  0.3f,  1.1f,  0.6f, -3.6f, -2.2f,  0.1f,  0.0f},
    {-0.6f,  4.7f,  0.3f, -0.3f, -2.2f,  1.5f,  0.4f, -1.0f,  0.6f, -2.4f, -2.2f,  2.7f, -1.7f, -3.2f, -0.9f, -0.2f, -0.2f, -1.6f, -1.8f, -2.0f,  0.0f},
    {-0.3f,  0.3f,  3.8f,  2.2f, -1.8f,  0.7f,  0.9f,  0.4f,  1.2f, -2.8f, -3.0f,  0.8f, -2.2f, -3.1f, -0.9f,  0.9f,  0.5f, -3.6f, -1.4f, -2.2f,  0.0f},
    {-0.3f, -0.3f,  2.2f,  4.7f, -3.2f,  0.9f,  2.7f,  0.1f,  0.4f, -3.8f, -4.0f,  0.5f, -3.0f, -4.5f, -0.7f,  0.5f,  0.0f, -5.2f, -2.8f, -2.9f,  0.0f},
    { 0.5f, -2.2f, -1.8f, -3.2f, 11.5f, -2.4f, -3.0f, -2.0f, -1.3f, -1.1f, -1.5f, -2.8f, -0.9f, -0.8f, -3.1f,  0.1f, -0.5f, -1.0f, -0.5f,  0.0f,  0.0f},
    {-0.2f,  1.5f,  0.7f,  0.9f, -2.4f,  2.7f,  1.7f, -1.0f,  1.2f, -1.9f, -1.6f,  1.5f, -1.0f, -2.6f, -0.2f,  0.2f,  0.0f, -2.7f, -1.7f, -1.5f,  0.0f},
    { 0.0f,  0.4f,  0.9f,  2.7f, -3.0f,  1.7f,  3.6f, -0.8f,  0.4f, -2.7f, -2.8f,  1.2f, -2.0f, -3.9f, -0.5f,  0.2f, -0.1f, -4.3f, -2.7f, -1.9f,  0.0f},
    { 0.5f, -1.0f,  0.4f,  0.1f, -2.0f, -1.0f, -0.8f,  6.6f, -1.4f, -4.5f, -4.4f, -1.1f, -3.5f, -5.2f, -1.6f,  0.4f, -1.1f, -4.0f, -4.0f, -3.3f,  0.0f},
    {-0.8f,  0.6f,  1.2f,  0.4f, -1.3f,  1.2f,  0.4f, -1.4f,  6.0f, -2.2f, -1.9f,  0.6f, -1.3f, -0.1f, -1.1f, -0.2f, -0.3f, -0.8f,  2.2f, -2.0f,  0.0f},
    {-0.8f, -2.4f, -2.8f, -3.8f, -1.1f, -1.9f, -2.7f, -4.5f, -2.2f,  4.0f,  2.8f, -2.1f,  2.5f,  1.0f, -2.6f, -1.8f, -0.6f, -1.8f, -0.7f,  3.1f,  0.0f},
    {-1.2f, -2.2f, -3.0f, -4.0f, -1.5f, -1.6f, -2.8f, -4.4f, -1.9f,  2.8f,  4.0f, -2.1f,  2.8f,  2.0f, -2.3f, -2.1f, -1.3f, -0.7f,  0.0f,  1.8f,  0.0f},
    {-0.4f,  2.7f,  0.8f,  0.5f, -2.8f,  1.5f,  1.2f, -1.1f,  0.6f, -2.1f, -2.1f,  3.2f, -1.4f, -3.3f, -0.6f,  0.1f,  0.1f, -3.5f, -2.1f, -1.7f,  0.0f},
    {-0.7f, -1.7f, -2.2f, -3.0f, -0.9f, -1.0f, -2.0f, -3.5f, -1.3f,  2.5f,  2.8f, -1.4f,  4.3f,  1.6f, -2.4f, -1.4f, -0.6f, -1.0f, -0.2f,  1.6f,  0.0f},
    {-2.3f, -3.2f, -3.1f, -4.5f, -0.8f, -2.6f, -3.9f, -5.2f, -0.1f,  1.0f,  2.0f, -3.3f,  1.6f,  7.0f, -3.8f, -2.8f, -2.2f,  3.6f,  5.1f,  0.1f,  0.0f},
    { 0.3f, -0.9f, -0.9f, -0.7f, -3.1f, -0.2f, -0.5f, -1.6f, -1.1f, -2.6f, -2.3f, -0.6f, -2.4f, -3.8f,  7.6f,  0.4f,  0.1f, -5.0f, -3.1f, -1.8f,  0.0f},
    { 1.1f, -0.2f,  0.9f,  0.5f,  0.1f,  0.2f,  0.2f,  0.4f, -0.2f, -1.8f, -2.1f,  0.1f, -1.4f, -2.8f,  0.4f,  2.2f,  1.5f, -3.3f, -1.9f, -1.0f,  0.0f},
    { 0.6f, -0.2f,  0.5f,  0.0f, -0.5f,  0.0f, -0.1f, -1.1f, -0.3f, -0.6f, -1.3f,  0.1f, -0.6f, -2.2f,  0.1f,  1.5f,  2.5f, -3.5f, -1.9f,  0.0f,  0.0f},
    {-3.6f, -1.6f, -3.6f, -5.2f, -1.0f, -2.7f, -4.3f, -4.0f, -0.8f, -1.8f, -0.7f, -3.5f, -1.0f,  3.6f, -5.0f, -3.3f, -3.5f, 14.2f,  4.1f, -2.6f,  0.0f},
    {-2.2f, -1.8f, -1.4f, -2.8f, -0.5f, -1.7f, -2.7f, -4.0f,  2.2f, -0.7f,  0.0f, -2.1f, -0.2f,  5.1f, -3.1f, -1.9f, -1.9f,  4.1f,  7.8f, -1.1f,  0.0f},
    { 0.1f, -2.0f, -2.2f, -2.9f,  0.0f, -1.5f, -1.9f, -3.3f, -2.0f,  3.1f,  1.8f, -1.7f,  1.6f,  0.1f, -1.8f, -1.0f,  0.0f, -2.6f, -1.1f,  3.4f,  0.0f},
    { 0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f}
};

// BLOSUM62 matrix (half-bit units)
// Order: A R N D C Q E G H I L K M F P S T W Y V X
static const float BLOSUM62[21][21] = {
    { 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0,  0},
    {-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3,  0},
    {-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  0},
    {-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  0},
    { 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1,  0},
    {-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0},
    {-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  0},
    { 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3,  0},
    {-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3,  0},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1,  0},
    {-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0},
    {-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1,  0},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1,  0},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2,  0},
    { 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0},
    { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0,  0},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3,  0},
    {-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1,  0},
    { 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0}
};

struct Sequence {
    string header;
    string residues;
    vector<int> encoded;
};

static bool is_gap_char(char c) {
    return c == '-' || c == '~' || c == '.' || c == '+' || c == '#';
}

static vector<Sequence> read_fasta(const string& path) {
    ifstream in(path);
    if (!in) {
        cerr << "Error opening input file: " << path << "\n";
        exit(1);
    }
    vector<Sequence> seqs;
    string line;
    while (getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || isspace((unsigned char)line.back()))) {
            line.pop_back();
        }
        size_t first = 0;
        while (first < line.size() && isspace((unsigned char)line[first])) first++;
        if (first >= line.size()) continue;
        line = line.substr(first);
        if (line[0] == '>') {
            Sequence s;
            s.header = line;
            seqs.push_back(move(s));
        } else if (!seqs.empty()) {
            for (char c : line) {
                if (!isspace((unsigned char)c) && !is_gap_char(c)) {
                    seqs.back().residues.push_back(toupper((unsigned char)c));
                }
            }
        }
    }
    for (auto& s : seqs) {
        s.encoded.resize(s.residues.size());
        for (size_t i = 0; i < s.residues.size(); ++i) {
            s.encoded[i] = aa_to_idx(s.residues[i]);
        }
    }
    return seqs;
}

static constexpr float NEG_INF = -1e30f;

// 65536-interval Chebyshev-centered linear interpolation table for log1p(exp(-x)) on [0, 16]
static constexpr int LSE_N = 65536;
static float LSE_VAL[LSE_N + 1];
static float LSE_SLOPE[LSE_N + 1];

static void init_lse_table() {
    const double step = 16.0 / LSE_N;
    for (int i = 0; i < LSE_N; ++i) {
        double x0 = i * step;
        double x1 = (i + 1) * step;
        double xm = x0 + 0.5 * step;
        double y0 = log1p(exp(-x0));
        double y1 = log1p(exp(-x1));
        double ym = log1p(exp(-xm));
        double delta = ym - 0.5 * (y0 + y1);
        LSE_VAL[i] = (float)(y0 + 0.5 * delta);
        LSE_SLOPE[i] = (float)(y1 - y0);
    }
    LSE_VAL[LSE_N] = 0.0f;
    LSE_SLOPE[LSE_N] = 0.0f;
}

static inline float log_sum_exp(float a, float b) {
    float hi = (a > b) ? a : b;
    float lo = (a > b) ? b : a;
    if (lo <= -1e20f) return hi;
    float diff = hi - lo;
    if (diff >= 16.0f) return hi;
    float idx_f = diff * (LSE_N / 16.0f);
    int idx = (int)idx_f;
    float frac = idx_f - (float)idx;
    return hi + (LSE_VAL[idx] + frac * LSE_SLOPE[idx]);
}

struct SparseCell {
    int j;
    float p;
};

using SparseMatrix = vector<vector<SparseCell>>;

// Exact pairwise Maximum Expected Accuracy (MEA) DP over sparse posterior matrix
static float compute_pairwise_mea(int Lx, int Ly, const SparseMatrix& postXY) {
    if (Lx == 0 || Ly == 0) return 0.0f;
    vector<float> dp(Ly + 1, 0.0f);
    for (int i = 0; i < Lx; ++i) {
        const auto& row = postXY[i];
        if (row.empty()) continue;
        for (int k = (int)row.size() - 1; k >= 0; --k) {
            int j = row[k].j;
            float cand = dp[j] + row[k].p;
            if (cand > dp[j + 1]) dp[j + 1] = cand;
        }
        for (int k = 0; k < (int)row.size(); ++k) {
            int j_start = row[k].j + 1;
            int j_end = (k + 1 < (int)row.size()) ? (row[k + 1].j + 1) : (Ly + 1);
            float v = dp[j_start];
            for (int j = j_start + 1; j < j_end; ++j) {
                if (v > dp[j]) dp[j] = v;
                else v = dp[j];
            }
        }
    }
    return dp[Ly] / (float)min(Lx, Ly);
}

// Compute pairwise posterior match probability matrix using a 3-model ensemble:
// 1. Global Partition Function (Miyazawa 1995) over Gonnet250 with double-terminal overhang state
// 2. 5-state double-affine Pair-HMM (Do et al. 2005) over BLOSUM62 with double-terminal overhang state
// 3. Smith-Waterman Local Alignment Partition Function over Gonnet250
// Combined via weighted root-mean-square pooling (w_pf = 0.40, w_hmm = 0.40, w_loc = 0.20).
static void compute_pairwise_posterior(
    const Sequence& seqX,
    const Sequence& seqY,
    SparseMatrix& postXY,
    SparseMatrix& postYX,
    float& eaXY
) {
    int Lx = (int)seqX.encoded.size();
    int Ly = (int)seqY.encoded.size();
    postXY.assign(Lx, {});
    postYX.assign(Ly, {});
    if (Lx == 0 || Ly == 0) {
        eaXY = 0.0f;
        return;
    }

    int stride = Ly + 1;
    int total = (Lx + 1) * stride;

    constexpr float w_pf = 0.40f;
    constexpr float w_hmm = 0.40f;
    constexpr float w_loc = 0.20f;
    constexpr float dbl_term_go = -2.5f;

    vector<float> fM(total, NEG_INF);
    vector<float> p2_sum(Lx * Ly, 0.0f);

    // --- Model 1: Global Gonnet Partition Function ---
    {
        constexpr float beta = 0.20f;
        constexpr float pf_go = -19.0f * beta;
        constexpr float pf_ge = -1.0f * beta;
        constexpr float pf_term_go = 0.0f;
        constexpr float pf_term_ge = 0.85f * pf_ge;

        vector<float> fX_prev(stride, NEG_INF), fX_cur(stride, NEG_INF);
        vector<float> fY_prev(stride, NEG_INF), fY_cur(stride, NEG_INF);

        fM[0] = 0.0f;
        for (int j = 1; j <= Ly; ++j) {
            fY_prev[j] = pf_term_go + j * pf_term_ge;
        }

        for (int i = 1; i <= Lx; ++i) {
            int a = seqX.encoded[i - 1];
            const float* score_row = GONNET[a];
            float open_x = (i == Lx) ? (pf_term_go + pf_term_ge) : (pf_go + pf_ge);
            float ext_x = (i == Lx) ? pf_term_ge : pf_ge;
            float* fM_row = &fM[i * stride];
            const float* fM_prev = &fM[(i - 1) * stride];

            fM_row[0] = NEG_INF;
            fX_cur[0] = pf_term_go + i * pf_term_ge;
            fY_cur[0] = NEG_INF;

            for (int j = 1; j <= Ly; ++j) {
                int b = seqY.encoded[j - 1];
                float sub = beta * score_row[b];

                float prevM = log_sum_exp(fM_prev[j - 1], log_sum_exp(fX_prev[j - 1], fY_prev[j - 1]));
                if (i > 1 && j > 1) {
                    float flk = dbl_term_go + ((i - 1) + (j - 1)) * pf_term_ge;
                    prevM = log_sum_exp(prevM, flk);
                }
                fM_row[j] = prevM + sub;

                float open_y = (j == Ly) ? (pf_term_go + pf_term_ge) : (pf_go + pf_ge);
                float ext_y = (j == Ly) ? pf_term_ge : pf_ge;
                fX_cur[j] = log_sum_exp(fM_prev[j] + open_y, fX_prev[j] + ext_y);
                fY_cur[j] = log_sum_exp(fM_row[j - 1] + open_x, fY_cur[j - 1] + ext_x);
            }
            swap(fX_prev, fX_cur);
            swap(fY_prev, fY_cur);
        }

        int end_idx = Lx * stride + Ly;
        float Z_pf = log_sum_exp(fM[end_idx], log_sum_exp(fX_prev[Ly], fY_prev[Ly]));
        for (int i = 1; i < Lx; ++i) {
            const float* fM_row = &fM[i * stride];
            for (int j = 1; j < Ly; ++j) {
                float flk = dbl_term_go + ((Lx - i) + (Ly - j)) * pf_term_ge;
                Z_pf = log_sum_exp(Z_pf, fM_row[j] + flk);
            }
        }

        vector<float> bM_next(stride, NEG_INF), bM_cur(stride, NEG_INF);
        vector<float> bX_next(stride, NEG_INF), bX_cur(stride, NEG_INF);

        for (int i = Lx; i >= 1; --i) {
            float open_x = (i == Lx) ? (pf_term_go + pf_term_ge) : (pf_go + pf_ge);
            float ext_x = (i == Lx) ? pf_term_ge : pf_ge;
            float bY_right = (i == Lx) ? 0.0f : NEG_INF;
            const float* fM_row = &fM[i * stride];
            float* p2_row = &p2_sum[(i - 1) * Ly];
            const float* score_row_next = (i < Lx) ? GONNET[seqX.encoded[i]] : nullptr;

            for (int j = Ly; j >= 1; --j) {
                float m_val = NEG_INF;
                float x_val = NEG_INF;
                float y_val = NEG_INF;
                if (i == Lx && j == Ly) {
                    m_val = 0.0f;
                    x_val = 0.0f;
                    y_val = 0.0f;
                } else {
                    if (i < Lx && j < Ly) {
                        m_val = dbl_term_go + ((Lx - i) + (Ly - j)) * pf_term_ge;
                        float sub = beta * score_row_next[seqY.encoded[j]];
                        float d = bM_next[j + 1] + sub;
                        m_val = log_sum_exp(m_val, d);
                        x_val = d;
                        y_val = d;
                    }
                    if (i < Lx) {
                        float open_y = (j == Ly) ? (pf_term_go + pf_term_ge) : (pf_go + pf_ge);
                        float ext_y = (j == Ly) ? pf_term_ge : pf_ge;
                        m_val = log_sum_exp(m_val, bX_next[j] + open_y);
                        x_val = log_sum_exp(x_val, bX_next[j] + ext_y);
                    }
                    if (j < Ly) {
                        m_val = log_sum_exp(m_val, bY_right + open_x);
                        y_val = log_sum_exp(y_val, bY_right + ext_x);
                    }
                }
                bM_cur[j] = m_val;
                bX_cur[j] = x_val;
                bY_right = y_val;

                float log_pf = fM_row[j] + m_val - Z_pf;
                if (log_pf > -10.0f) {
                    float p_pf = min(1.0f, expf(log_pf));
                    p2_row[j - 1] += w_pf * p_pf * p_pf;
                }
            }
            swap(bM_next, bM_cur);
            swap(bX_next, bX_cur);
        }
    }

    // --- Model 2: 5-state double-affine Pair-HMM ---
    {
        constexpr float lambda = 0.3176f;
        constexpr float sub_offset = 0.15f;
        constexpr float d1 = 0.019931f, e1 = 0.79433f;
        constexpr float d2 = 0.003081f, e2 = 0.89880f;
        const float tMM = logf(1.0f - 2.0f * d1 - 2.0f * d2);
        const float tMI1 = logf(d1), tI1M = logf(1.0f - e1), tI1I1 = logf(e1);
        const float tMI2 = logf(d2), tI2M = logf(1.0f - e2), tI2I2 = logf(e2);
        const float open1 = tMI1 + tI1M - tMM;
        const float open2 = tMI2 + tI2M - tMM;
        constexpr float hmm_term_go = 0.0f;
        const float hmm_term_ge = 0.85f * tI2I2;

        float hmm_sub_mat[21][21];
        for (int a = 0; a < 21; ++a) {
            for (int b = 0; b < 21; ++b) {
                hmm_sub_mat[a][b] = tMM + lambda * BLOSUM62[a][b] + sub_offset;
            }
        }

        vector<float> hFX1_prev(stride, NEG_INF), hFX1_cur(stride, NEG_INF);
        vector<float> hFY1_prev(stride, NEG_INF), hFY1_cur(stride, NEG_INF);
        vector<float> hFX2_prev(stride, NEG_INF), hFX2_cur(stride, NEG_INF);
        vector<float> hFY2_prev(stride, NEG_INF), hFY2_cur(stride, NEG_INF);

        fM[0] = 0.0f;
        for (int j = 1; j <= Ly; ++j) {
            fM[j] = NEG_INF;
            hFY2_prev[j] = hmm_term_go + j * hmm_term_ge;
        }

        for (int i = 1; i <= Lx; ++i) {
            int a = seqX.encoded[i - 1];
            const float* sub_row = hmm_sub_mat[a];
            bool term_x = (i == Lx);
            float* hFM_row = &fM[i * stride];
            const float* hFM_prev = &fM[(i - 1) * stride];

            hFM_row[0] = NEG_INF;
            hFX1_cur[0] = NEG_INF;
            hFY1_cur[0] = NEG_INF;
            hFX2_cur[0] = hmm_term_go + i * hmm_term_ge;
            hFY2_cur[0] = NEG_INF;

            for (int j = 1; j <= Ly; ++j) {
                int b = seqY.encoded[j - 1];
                float sub = sub_row[b];

                float from_diag = log_sum_exp(
                    hFM_prev[j - 1],
                    log_sum_exp(
                        log_sum_exp(hFX1_prev[j - 1], hFY1_prev[j - 1]),
                        log_sum_exp(hFX2_prev[j - 1], hFY2_prev[j - 1])
                    )
                );
                if (i > 1 && j > 1) {
                    float flk = dbl_term_go + ((i - 1) + (j - 1)) * hmm_term_ge;
                    from_diag = log_sum_exp(from_diag, flk);
                }
                hFM_row[j] = from_diag + sub;

                if (j == Ly) {
                    hFX1_cur[j] = NEG_INF;
                    hFX2_cur[j] = log_sum_exp(hFM_prev[j] + hmm_term_go + hmm_term_ge, hFX2_prev[j] + hmm_term_ge);
                } else {
                    hFX1_cur[j] = log_sum_exp(hFM_prev[j] + open1, hFX1_prev[j] + tI1I1);
                    hFX2_cur[j] = log_sum_exp(hFM_prev[j] + open2, hFX2_prev[j] + tI2I2);
                }

                if (term_x) {
                    hFY1_cur[j] = NEG_INF;
                    hFY2_cur[j] = log_sum_exp(hFM_row[j - 1] + hmm_term_go + hmm_term_ge, hFY2_cur[j - 1] + hmm_term_ge);
                } else {
                    hFY1_cur[j] = log_sum_exp(hFM_row[j - 1] + open1, hFY1_cur[j - 1] + tI1I1);
                    hFY2_cur[j] = log_sum_exp(hFM_row[j - 1] + open2, hFY2_cur[j - 1] + tI2I2);
                }
            }
            swap(hFX1_prev, hFX1_cur);
            swap(hFY1_prev, hFY1_cur);
            swap(hFX2_prev, hFX2_cur);
            swap(hFY2_prev, hFY2_cur);
        }

        int end_idx = Lx * stride + Ly;
        float Z_hmm = log_sum_exp(
            fM[end_idx],
            log_sum_exp(
                log_sum_exp(hFX1_prev[Ly], hFY1_prev[Ly]),
                log_sum_exp(hFX2_prev[Ly], hFY2_prev[Ly])
            )
        );
        for (int i = 1; i < Lx; ++i) {
            const float* hFM_row = &fM[i * stride];
            for (int j = 1; j < Ly; ++j) {
                float flk = dbl_term_go + ((Lx - i) + (Ly - j)) * hmm_term_ge;
                Z_hmm = log_sum_exp(Z_hmm, hFM_row[j] + flk);
            }
        }

        vector<float> hBM_next(stride, NEG_INF), hBM_cur(stride, NEG_INF);
        vector<float> hBX1_next(stride, NEG_INF), hBX1_cur(stride, NEG_INF);
        vector<float> hBX2_next(stride, NEG_INF), hBX2_cur(stride, NEG_INF);

        for (int i = Lx; i >= 1; --i) {
            bool term_x = (i == Lx);
            float hBY1_right = (i == Lx) ? 0.0f : NEG_INF;
            float hBY2_right = (i == Lx) ? 0.0f : NEG_INF;
            const float* hFM_row = &fM[i * stride];
            float* p2_row = &p2_sum[(i - 1) * Ly];
            const float* sub_row_next = (i < Lx) ? hmm_sub_mat[seqX.encoded[i]] : nullptr;

            for (int j = Ly; j >= 1; --j) {
                float m_val = NEG_INF;
                float x1_val = NEG_INF, y1_val = NEG_INF;
                float x2_val = NEG_INF, y2_val = NEG_INF;
                if (i == Lx && j == Ly) {
                    m_val = 0.0f;
                    x1_val = 0.0f; y1_val = 0.0f;
                    x2_val = 0.0f; y2_val = 0.0f;
                } else {
                    if (i < Lx && j < Ly) {
                        m_val = dbl_term_go + ((Lx - i) + (Ly - j)) * hmm_term_ge;
                        float d = hBM_next[j + 1] + sub_row_next[seqY.encoded[j]];
                        m_val = log_sum_exp(m_val, d);
                        x1_val = d;
                        y1_val = d;
                        x2_val = d;
                        y2_val = d;
                    }
                    if (i < Lx) {
                        if (j == Ly) {
                            m_val = log_sum_exp(m_val, hBX2_next[j] + hmm_term_go + hmm_term_ge);
                            x2_val = log_sum_exp(x2_val, hBX2_next[j] + hmm_term_ge);
                        } else {
                            m_val = log_sum_exp(m_val, log_sum_exp(hBX1_next[j] + open1, hBX2_next[j] + open2));
                            x1_val = log_sum_exp(x1_val, hBX1_next[j] + tI1I1);
                            x2_val = log_sum_exp(x2_val, hBX2_next[j] + tI2I2);
                        }
                    }
                    if (j < Ly) {
                        if (term_x) {
                            m_val = log_sum_exp(m_val, hBY2_right + hmm_term_go + hmm_term_ge);
                            y2_val = log_sum_exp(y2_val, hBY2_right + hmm_term_ge);
                        } else {
                            m_val = log_sum_exp(m_val, log_sum_exp(hBY1_right + open1, hBY2_right + open2));
                            y1_val = log_sum_exp(y1_val, hBY1_right + tI1I1);
                            y2_val = log_sum_exp(y2_val, hBY2_right + tI2I2);
                        }
                    }
                }
                hBM_cur[j] = m_val;
                hBX1_cur[j] = x1_val;
                hBX2_cur[j] = x2_val;
                hBY1_right = y1_val;
                hBY2_right = y2_val;

                float log_hmm = hFM_row[j] + m_val - Z_hmm;
                if (log_hmm > -10.0f) {
                    float p_hmm = min(1.0f, expf(log_hmm));
                    p2_row[j - 1] += w_hmm * p_hmm * p_hmm;
                }
            }
            swap(hBM_next, hBM_cur);
            swap(hBX1_next, hBX1_cur);
            swap(hBX2_next, hBX2_cur);
        }
    }

    // --- Model 3: Smith-Waterman Local Alignment Partition Function ---
    {
        constexpr float loc_beta = 0.25f;
        constexpr float loc_go = -22.0f * loc_beta;
        constexpr float loc_ge = -1.0f * loc_beta;

        float loc_sub_mat[21][21];
        for (int a = 0; a < 21; ++a) {
            for (int b = 0; b < 21; ++b) {
                loc_sub_mat[a][b] = loc_beta * GONNET[a][b];
            }
        }

        vector<float> lFX_prev(stride, NEG_INF), lFX_cur(stride, NEG_INF);
        vector<float> lFY_prev(stride, NEG_INF), lFY_cur(stride, NEG_INF);

        for (int j = 0; j <= Ly; ++j) fM[j] = NEG_INF;

        float Z_loc = 0.0f;
        for (int i = 1; i <= Lx; ++i) {
            int a = seqX.encoded[i - 1];
            const float* sub_row = loc_sub_mat[a];
            float* lFM_row = &fM[i * stride];
            const float* lFM_prev = &fM[(i - 1) * stride];

            lFM_row[0] = NEG_INF;
            lFX_cur[0] = NEG_INF;
            lFY_cur[0] = NEG_INF;

            for (int j = 1; j <= Ly; ++j) {
                int b = seqY.encoded[j - 1];
                float prev = log_sum_exp(0.0f, log_sum_exp(lFM_prev[j - 1], log_sum_exp(lFX_prev[j - 1], lFY_prev[j - 1])));
                lFM_row[j] = prev + sub_row[b];
                Z_loc = log_sum_exp(Z_loc, lFM_row[j]);

                lFX_cur[j] = log_sum_exp(lFM_prev[j] + loc_go + loc_ge, lFX_prev[j] + loc_ge);
                lFY_cur[j] = log_sum_exp(lFM_row[j - 1] + loc_go + loc_ge, lFY_cur[j - 1] + loc_ge);
            }
            swap(lFX_prev, lFX_cur);
            swap(lFY_prev, lFY_cur);
        }

        vector<float> lBM_next(stride, NEG_INF), lBM_cur(stride, NEG_INF);
        vector<float> lBX_next(stride, NEG_INF), lBX_cur(stride, NEG_INF);

        for (int i = Lx; i >= 1; --i) {
            float lBY_right = NEG_INF;
            const float* lFM_row = &fM[i * stride];
            float* p2_row = &p2_sum[(i - 1) * Ly];
            const float* sub_row_next = (i < Lx) ? loc_sub_mat[seqX.encoded[i]] : nullptr;

            for (int j = Ly; j >= 1; --j) {
                float m_val = 0.0f;
                float x_val = NEG_INF;
                float y_val = NEG_INF;

                if (i < Lx && j < Ly) {
                    float d = lBM_next[j + 1] + sub_row_next[seqY.encoded[j]];
                    m_val = log_sum_exp(0.0f, d);
                    x_val = d;
                    y_val = d;
                }
                if (i < Lx) {
                    m_val = log_sum_exp(m_val, lBX_next[j] + loc_go + loc_ge);
                    x_val = log_sum_exp(x_val, lBX_next[j] + loc_ge);
                }
                if (j < Ly) {
                    m_val = log_sum_exp(m_val, lBY_right + loc_go + loc_ge);
                    y_val = log_sum_exp(y_val, lBY_right + loc_ge);
                }
                lBM_cur[j] = m_val;
                lBX_cur[j] = x_val;
                lBY_right = y_val;

                float log_loc = lFM_row[j] + m_val - Z_loc;
                if (log_loc > -10.0f) {
                    float p_loc = min(1.0f, expf(log_loc));
                    p2_row[j - 1] += w_loc * p_loc * p_loc;
                }
            }
            swap(lBM_next, lBM_cur);
            swap(lBX_next, lBX_cur);
        }
    }

    constexpr float cutoff = 0.01f;
    constexpr float cutoff2 = cutoff * cutoff;
    for (int i = 0; i < Lx; ++i) {
        const float* p2_row = &p2_sum[i * Ly];
        for (int j = 0; j < Ly; ++j) {
            float p2 = p2_row[j];
            if (p2 >= cutoff2) {
                float p = sqrtf(p2);
                postXY[i].push_back({j, p});
                postYX[j].push_back({i, p});
            }
        }
    }

    eaXY = compute_pairwise_mea(Lx, Ly, postXY);
}

// Bridge-weighted probabilistic consistency transformation (ProbCons / T-Coffee style)
// Weights direct pair (x, y) by 1.5 * (w_x + w_y) * E(x, y)^0.75 and each intermediate
// bridge z by w_z * (sqrt(E(x, z) * E(z, y)))^0.75.
static vector<SparseMatrix> consistency_transform(
    int N,
    const vector<Sequence>& seqs,
    const vector<SparseMatrix>& post,
    const vector<float>& weights,
    const vector<float>& ea
) {
    vector<SparseMatrix> next_post(N * N);
    constexpr float bridge_pow = 0.75f;
    constexpr float self_scale = 1.5f;
    constexpr float cons_cutoff = 0.01f;

    vector<pair<int, int>> pairs;
    for (int x = 0; x < N; ++x) {
        for (int y = x + 1; y < N; ++y) {
            pairs.push_back({x, y});
        }
    }

    struct BridgeInfo {
        const SparseMatrix* Pxz;
        const SparseMatrix* Pzy;
        float wz;
    };

    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < pairs.size(); ++idx) {
        int x = pairs[idx].first;
        int y = pairs[idx].second;
        int Lx = (int)seqs[x].encoded.size();
        int Ly = (int)seqs[y].encoded.size();

        SparseMatrix resXY(Lx);
        SparseMatrix resYX(Ly);
        vector<float> accum(Ly, 0.0f);
        vector<int> touched;
        touched.reserve(Ly);

        const SparseMatrix& Pxy = post[x * N + y];
        float e_xy = max(0.01f, ea[x * N + y]);
        float w_xy = self_scale * (weights[x] + weights[y]) * powf(e_xy, bridge_pow);

        vector<BridgeInfo> bridges;
        bridges.reserve(N);
        float sum_bw = 0.0f;
        for (int z = 0; z < N; ++z) {
            if (z == x || z == y) continue;
            float e_xz = max(0.01f, ea[x * N + z]);
            float e_zy = max(0.01f, ea[z * N + y]);
            float bw = powf(sqrtf(e_xz * e_zy), bridge_pow);
            float wz = weights[z] * bw;
            sum_bw += wz;
            bridges.push_back({&post[x * N + z], &post[z * N + y], wz});
        }
        float pair_total_w = w_xy + sum_bw;
        float inv_total_w = 1.0f / pair_total_w;

        for (int i = 0; i < Lx; ++i) {
            for (const auto& cell : Pxy[i]) {
                if (accum[cell.j] == 0.0f) touched.push_back(cell.j);
                accum[cell.j] += w_xy * cell.p;
            }
            for (const auto& br : bridges) {
                const auto& row_xz = (*br.Pxz)[i];
                if (row_xz.empty()) continue;
                float wz = br.wz;
                const SparseMatrix& Pzy = *br.Pzy;
                for (const auto& cxz : row_xz) {
                    float pxz = wz * cxz.p;
                    for (const auto& czy : Pzy[cxz.j]) {
                        if (accum[czy.j] == 0.0f) touched.push_back(czy.j);
                        accum[czy.j] += pxz * czy.p;
                    }
                }
            }

            sort(touched.begin(), touched.end());
            for (int j : touched) {
                float p = min(1.0f, accum[j] * inv_total_w);
                accum[j] = 0.0f;
                if (p >= cons_cutoff) {
                    resXY[i].push_back({j, p});
                    resYX[j].push_back({i, p});
                }
            }
            touched.clear();
        }

        next_post[x * N + y] = move(resXY);
        next_post[y * N + x] = move(resYX);
    }
    return next_post;
}

struct Profile {
    vector<int> seq_ids;
    int length = 0;
    // pos_map[s_idx][col] = 0-based residue index in seqs[seq_ids[s_idx]], or -1 if gap
    vector<vector<int>> pos_map;
};

static Profile make_single_profile(int seq_id, int len) {
    Profile p;
    p.seq_ids = {seq_id};
    p.length = len;
    p.pos_map.resize(1, vector<int>(len));
    iota(p.pos_map[0].begin(), p.pos_map[0].end(), 0);
    return p;
}

// Align two profiles by Maximum Expected Accuracy (MEA) dynamic programming
static Profile align_profiles(
    const Profile& A,
    const Profile& B,
    int N,
    const vector<Sequence>& seqs,
    const vector<SparseMatrix>& post,
    const vector<float>& weights,
    const vector<pair<int, int>>* orig_aligned_cols = nullptr,
    bool* improved = nullptr
) {
    int La = A.length;
    int Lb = B.length;
    if (La == 0 || Lb == 0) {
        if (improved) *improved = false;
        Profile C;
        C.seq_ids = A.seq_ids;
        C.seq_ids.insert(C.seq_ids.end(), B.seq_ids.begin(), B.seq_ids.end());
        C.length = La + Lb;
        for (const auto& row : A.pos_map) {
            vector<int> r = row;
            r.resize(C.length, -1);
            C.pos_map.push_back(move(r));
        }
        for (const auto& row : B.pos_map) {
            vector<int> r(La, -1);
            r.insert(r.end(), row.begin(), row.end());
            C.pos_map.push_back(move(r));
        }
        return C;
    }

    // Build column-to-column match score matrix S[La][Lb]
    vector<float> S(La * Lb, 0.0f);

    size_t nA = A.seq_ids.size();
    size_t nB = B.seq_ids.size();

    vector<vector<int>> res_to_col_B(nB);
    for (size_t bi = 0; bi < nB; ++bi) {
        int y = B.seq_ids[bi];
        res_to_col_B[bi].assign(seqs[y].encoded.size(), -1);
        const int* pmap_b = B.pos_map[bi].data();
        int* r2c_b = res_to_col_B[bi].data();
        for (int cb = 0; cb < Lb; ++cb) {
            int pos = pmap_b[cb];
            if (pos >= 0) r2c_b[pos] = cb;
        }
    }

    if (nA * nB >= 64) {
        #pragma omp parallel for schedule(static)
        for (int ca = 0; ca < La; ++ca) {
            float* s_row = &S[ca * Lb];
            for (size_t ai = 0; ai < nA; ++ai) {
                int i = A.pos_map[ai][ca];
                if (i < 0) continue;
                int x = A.seq_ids[ai];
                float wx = weights[x];
                const SparseMatrix* post_x = &post[x * N];
                for (size_t bi = 0; bi < nB; ++bi) {
                    int y = B.seq_ids[bi];
                    const auto& row_xy = post_x[y][i];
                    if (row_xy.empty()) continue;
                    float wxy = wx * weights[y];
                    const int* mapB = res_to_col_B[bi].data();
                    for (const auto& cell : row_xy) {
                        int cb = mapB[cell.j];
                        if (cb >= 0) s_row[cb] += wxy * cell.p;
                    }
                }
            }
        }
    } else {
        for (size_t ai = 0; ai < nA; ++ai) {
            int x = A.seq_ids[ai];
            float wx = weights[x];
            vector<int> res_to_col_A(seqs[x].encoded.size(), -1);
            for (int ca = 0; ca < La; ++ca) {
                int pos = A.pos_map[ai][ca];
                if (pos >= 0) res_to_col_A[pos] = ca;
            }
            for (size_t bi = 0; bi < nB; ++bi) {
                int y = B.seq_ids[bi];
                float wxy = wx * weights[y];
                const SparseMatrix& Pxy = post[x * N + y];
                const int* mapB = res_to_col_B[bi].data();
                for (size_t i = 0; i < Pxy.size(); ++i) {
                    int ca = res_to_col_A[i];
                    if (ca < 0) continue;
                    float* s_row = &S[ca * Lb];
                    for (const auto& cell : Pxy[i]) {
                        int cb = mapB[cell.j];
                        if (cb >= 0) s_row[cb] += wxy * cell.p;
                    }
                }
            }
        }
    }

    // MEA DP with zero gap penalties (posterior probabilities already account for indels)
    int stride = Lb + 1;
    int total = (La + 1) * stride;
    vector<float> dp(total, 0.0f);
    vector<uint8_t> trace(total, 0); // 0: match, 1: up (gap in B), 2: left (gap in A)

    for (int i = 1; i <= La; ++i) trace[i * stride + 0] = 1;
    for (int j = 1; j <= Lb; ++j) trace[0 * stride + j] = 2;

    for (int i = 1; i <= La; ++i) {
        const float* s_row = &S[(i - 1) * Lb];
        for (int j = 1; j <= Lb; ++j) {
            int idx = i * stride + j;
            float v_up = dp[(i - 1) * stride + j];
            float v_left = dp[i * stride + (j - 1)];
            float m_score = s_row[j - 1];
            float v_diag = dp[(i - 1) * stride + (j - 1)] + m_score;

            float best = v_up;
            uint8_t tr = 1;
            if (v_left > best) {
                best = v_left;
                tr = 2;
            }
            if (m_score > 0.0f && v_diag > best) {
                best = v_diag;
                tr = 0;
            }
            dp[idx] = best;
            trace[idx] = tr;
        }
    }

    // During iterative refinement, check if cross-group MEA score strictly improved before traceback
    if (orig_aligned_cols != nullptr && improved != nullptr) {
        float old_cross = 0.0f;
        for (const auto& p : *orig_aligned_cols) {
            old_cross += S[p.first * Lb + p.second];
        }
        float new_cross = dp[La * stride + Lb];
        if (new_cross <= old_cross + 1e-6f) {
            *improved = false;
            return Profile{};
        }
        *improved = true;
    }

    vector<pair<int, int>> cols;
    cols.reserve(La + Lb);
    int i = La, j = Lb;
    while (i > 0 || j > 0) {
        int idx = i * stride + j;
        uint8_t tr = trace[idx];
        if (tr == 0) {
            cols.push_back({i - 1, j - 1});
            i--; j--;
        } else if (tr == 1) {
            cols.push_back({i - 1, -1});
            i--;
        } else {
            cols.push_back({-1, j - 1});
            j--;
        }
    }
    reverse(cols.begin(), cols.end());

    Profile C;
    C.seq_ids.reserve(A.seq_ids.size() + B.seq_ids.size());
    C.seq_ids.insert(C.seq_ids.end(), A.seq_ids.begin(), A.seq_ids.end());
    C.seq_ids.insert(C.seq_ids.end(), B.seq_ids.begin(), B.seq_ids.end());
    C.length = (int)cols.size();
    C.pos_map.resize(C.seq_ids.size(), vector<int>(C.length, -1));

    for (int c = 0; c < C.length; ++c) {
        int ca = cols[c].first;
        int cb = cols[c].second;
        if (ca >= 0) {
            for (size_t s = 0; s < nA; ++s) C.pos_map[s][c] = A.pos_map[s][ca];
        }
        if (cb >= 0) {
            for (size_t s = 0; s < nB; ++s) C.pos_map[nA + s][c] = B.pos_map[s][cb];
        }
    }
    return C;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <in.fasta> <out.afa> [threads]\n";
        return 1;
    }
    init_lse_table();
    string in_path = argv[1];
    string out_path = argv[2];
    int threads = (argc >= 4) ? atoi(argv[3]) : 8;
    if (threads < 1) threads = 1;
    omp_set_num_threads(threads);

    vector<Sequence> seqs = read_fasta(in_path);
    int N = (int)seqs.size();
    if (N == 0) {
        ofstream out(out_path);
        return 0;
    }
    if (N == 1) {
        ofstream out(out_path);
        out << seqs[0].header << "\n" << seqs[0].residues << "\n";
        return 0;
    }

    // 1. All-pairs posterior probability matrices and expected accuracies
    vector<SparseMatrix> post(N * N);
    vector<float> ea(N * N, 0.0f);
    vector<pair<int, int>> pairs;
    pairs.reserve(N * (N - 1) / 2);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            pairs.push_back({i, j});
        }
    }

    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < pairs.size(); ++idx) {
        int i = pairs[idx].first;
        int j = pairs[idx].second;
        float e = 0.0f;
        compute_pairwise_posterior(seqs[i], seqs[j], post[i * N + j], post[j * N + i], e);
        ea[i * N + j] = e;
        ea[j * N + i] = e;
    }

    for (int i = 0; i < N; ++i) {
        int L = (int)seqs[i].encoded.size();
        post[i * N + i].resize(L);
        for (int pos = 0; pos < L; ++pos) {
            post[i * N + i][pos].push_back({pos, 1.0f});
        }
        ea[i * N + i] = 1.0f;
    }

    // 2. Redundancy-adjusted sequence weights: w_i = 1 / sum_j E(i, j)^3
    vector<float> weights(N, 1.0f);
    for (int i = 0; i < N; ++i) {
        float denom = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = max(0.0f, ea[i * N + j]);
            denom += e * e * e;
        }
        weights[i] = 1.0f / max(1.0f, denom);
    }

    // 3. Probabilistic consistency transformation (2 iterations)
    for (int iter = 0; iter < 2; ++iter) {
        post = consistency_transform(N, seqs, post, weights, ea);
        for (int i = 0; i < N; ++i) {
            int L = (int)seqs[i].encoded.size();
            post[i * N + i].assign(L, {});
            for (int pos = 0; pos < L; ++pos) {
                post[i * N + i][pos].push_back({pos, 1.0f});
            }
        }
    }

    // 4. Recompute pairwise MEA similarities from consistency-transformed posteriors for guide tree
    vector<float> tree_ea = ea;
    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < pairs.size(); ++idx) {
        int i = pairs[idx].first;
        int j = pairs[idx].second;
        float e = compute_pairwise_mea((int)seqs[i].encoded.size(), (int)seqs[j].encoded.size(), post[i * N + j]);
        tree_ea[i * N + j] = tree_ea[j * N + i] = e;
    }

    // 5. Progressive alignment along expected-accuracy guide tree
    vector<vector<int>> tree_subsets;
    vector<bool> active(N, true);
    vector<vector<int>> cluster_members(N);
    vector<vector<float>> cea(N, vector<float>(N, 0.0f));
    for (int i = 0; i < N; ++i) {
        cluster_members[i] = {i};
        tree_subsets.push_back({i});
        for (int j = 0; j < N; ++j) {
            cea[i][j] = tree_ea[i * N + j];
        }
    }

    struct MergeStep {
        int a, b;
    };
    vector<MergeStep> merge_order;
    merge_order.reserve(N - 1);

    for (int step = 0; step < N - 1; ++step) {
        int best_a = -1, best_b = -1;
        float best_e = -1.0f;
        for (int i = 0; i < N; ++i) {
            if (!active[i]) continue;
            for (int j = i + 1; j < N; ++j) {
                if (!active[j]) continue;
                if (cea[i][j] > best_e) {
                    best_e = cea[i][j];
                    best_a = i;
                    best_b = j;
                }
            }
        }
        merge_order.push_back({best_a, best_b});
        cluster_members[best_a].insert(
            cluster_members[best_a].end(),
            cluster_members[best_b].begin(),
            cluster_members[best_b].end()
        );
        if ((int)cluster_members[best_a].size() < N) {
            tree_subsets.push_back(cluster_members[best_a]);
        }
        active[best_b] = false;
        for (int k = 0; k < N; ++k) {
            if (!active[k] || k == best_a) continue;
            float new_e = best_e * 0.5f * (cea[best_a][k] + cea[best_b][k]);
            cea[best_a][k] = new_e;
            cea[k][best_a] = new_e;
        }
    }

    vector<Profile> clusters(N);
    for (int i = 0; i < N; ++i) {
        clusters[i] = make_single_profile(i, (int)seqs[i].encoded.size());
    }
    for (const auto& step : merge_order) {
        clusters[step.a] = align_profiles(clusters[step.a], clusters[step.b], N, seqs, post, weights);
    }
    Profile final_msa = move(clusters[merge_order.back().a]);

    // 6. Iterative refinement (tree-branch bipartitions + random bipartitions + leave-one-out)
    auto try_partition = [&](const vector<bool>& in_A) -> bool {
        vector<int> rowsA, rowsB;
        Profile groupA, groupB;
        for (size_t idx = 0; idx < final_msa.seq_ids.size(); ++idx) {
            int sid = final_msa.seq_ids[idx];
            if (in_A[sid]) {
                rowsA.push_back((int)idx);
                groupA.seq_ids.push_back(sid);
            } else {
                rowsB.push_back((int)idx);
                groupB.seq_ids.push_back(sid);
            }
        }
        if (rowsA.empty() || rowsB.empty()) return false;
        int nA = (int)rowsA.size();
        int nB = (int)rowsB.size();
        groupA.pos_map.resize(nA);
        groupB.pos_map.resize(nB);
        for (int s = 0; s < nA; ++s) groupA.pos_map[s].reserve(final_msa.length);
        for (int s = 0; s < nB; ++s) groupB.pos_map[s].reserve(final_msa.length);

        vector<pair<int, int>> orig_aligned_cols;
        orig_aligned_cols.reserve(final_msa.length);
        for (int c = 0; c < final_msa.length; ++c) {
            bool anyA = false, anyB = false;
            for (int s = 0; s < nA; ++s) {
                if (final_msa.pos_map[rowsA[s]][c] >= 0) {
                    anyA = true;
                    break;
                }
            }
            for (int s = 0; s < nB; ++s) {
                if (final_msa.pos_map[rowsB[s]][c] >= 0) {
                    anyB = true;
                    break;
                }
            }
            int ca = -1, cb = -1;
            if (anyA) {
                ca = groupA.length++;
                for (int s = 0; s < nA; ++s) {
                    groupA.pos_map[s].push_back(final_msa.pos_map[rowsA[s]][c]);
                }
            }
            if (anyB) {
                cb = groupB.length++;
                for (int s = 0; s < nB; ++s) {
                    groupB.pos_map[s].push_back(final_msa.pos_map[rowsB[s]][c]);
                }
            }
            if (ca >= 0 && cb >= 0) {
                orig_aligned_cols.push_back({ca, cb});
            }
        }

        bool improved = false;
        Profile cand = align_profiles(groupA, groupB, N, seqs, post, weights, &orig_aligned_cols, &improved);
        if (improved) {
            final_msa = move(cand);
            return true;
        }
        return false;
    };

    // Tree-guided bipartitions (2 passes)
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& sub : tree_subsets) {
            vector<bool> in_A(N, false);
            for (int sid : sub) in_A[sid] = true;
            try_partition(in_A);
        }
    }

    // Random 2-way partitions (100 iterations)
    mt19937 rng(42);
    int num_random_ir = 100;
    for (int iter = 0; iter < num_random_ir; ++iter) {
        vector<bool> in_A(N, false);
        int countA = 0;
        for (int i = 0; i < N; ++i) {
            if (rng() & 1) {
                in_A[i] = true;
                countA++;
            }
        }
        if (countA == 0 || countA == N) {
            in_A[iter % N] = !in_A[iter % N];
        }
        try_partition(in_A);
    }

    // Final single-sequence leave-one-out pass
    for (int i = 0; i < N; ++i) {
        vector<bool> in_A(N, false);
        in_A[i] = true;
        try_partition(in_A);
    }

    // 7. Write aligned output in original input sequence order
    vector<int> id_to_row(N, 0);
    for (int r = 0; r < N; ++r) {
        id_to_row[final_msa.seq_ids[r]] = r;
    }

    ofstream out(out_path);
    if (!out) {
        cerr << "Error opening output file: " << out_path << "\n";
        return 1;
    }
    for (int i = 0; i < N; ++i) {
        int r = id_to_row[i];
        out << seqs[i].header << "\n";
        string row_str(final_msa.length, '-');
        const auto& pmap = final_msa.pos_map[r];
        for (int c = 0; c < final_msa.length; ++c) {
            int pos = pmap[c];
            if (pos >= 0) {
                row_str[c] = seqs[i].residues[pos];
            }
        }
        out << row_str << "\n";
    }
    return 0;
}
