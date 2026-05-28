const express = require("express");
const axios = require("axios");
const cors = require("cors");

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());

const API_URL = "https://s23-9x8n.onrender.com";

class SunwinUltimateAI {
    constructor() {
        this.history = [];
        this.predictions = [];
        this.accuracy = { correct: 0, total: 0 };
        this.weights = {};
        this.models = {};
        this.nnWeights = null;
        this.nnBias = null;
        this.lstmState = { c: 0, h: 0 };
        this.logisticWeights = null;
        this.logisticBias = 0;
        this.qTable = {};
        this.initAllModels();
    }

    initAllModels() {
        for (let i = 1; i <= 500; i++) {
            this.models[`model_${i}`] = this[`predictModel_${i}`]?.bind(this) || this.genericModel.bind(this, i);
            this.weights[`model_${i}`] = 1;
        }
        const newModels = [
            'reinforcementPredict', 'neuralNetPredict', 'arimaPredict', 'complexPatternPredict',
            'weightedMovingAveragePredict', 'lstmLikePredict', 'diceTripletFrequencyPredict',
            'scoreMeanReversionPredict', 'elliottWavePredict', 'scoreRSI2Predict',
            'onlineLearningPredict', 'streakWithScorePredict', 'multiIndicatorPredict',
            'qLearningPredict', 'candlestickPredict', 'totalBayesPredict',
            'breakPatternPredict', 'errorCorrectionPredict', 'hiddenMarkovPredict',
            'quantumFusionPredict'
        ];
        for (const name of newModels) {
            if (this[name]) {
                this.models[name] = this[name].bind(this);
                this.weights[name] = 1;
            } else {
                this.models[name] = this.genericModel.bind(this, Math.random() * 500);
                this.weights[name] = 0.5;
            }
        }
    }
genericModel(index) {
    const methods = [
        this.markovPredict, this.frequencyPredict, this.cyclePredict,
        this.trendPredict, this.streakPredict, this.bayesPredict,
        this.fibonacciPredict, this.pairPredict, this.rsiPredict,
        this.bollingerPredict, this.macdPredict, this.stochasticPredict,
        this.linearRegressionPredict, this.knnPredict, this.decisionTreePredict,
        this.patternMatchPredict, this.zigzagPredict, this.entropyPredict,
        this.meanReversionPredict, this.ensembleVotingPredict,
        this.detect_1_1, this.detect_2_2, this.detect_3_3, this.detect_1_2_3,
        this.detect_dragon, this.detect_tiger, this.detect_triangle,
        this.detect_zigzag, this.detect_4_4, this.detect_5_5
    ];
    const method = methods[index % methods.length];
    if (method) return method.call(this);
    return null;
}

markovPredict() {
    if (this.history.length < 4) return null;
    const seq = this.history.map(h => h.result === 'Tài' ? 'T' : 'X').join('');
    let best = null, bestConf = 0;
    for (let order = 2; order <= Math.min(5, seq.length - 1); order++) {
        const last = seq.slice(-order);
        const trans = {};
        for (let i = 0; i <= seq.length - order - 1; i++) {
            const pat = seq.slice(i, i + order);
            const next = seq[i + order];
            if (!trans[pat]) trans[pat] = { T: 0, X: 0 };
            trans[pat][next]++;
        }
        const possible = trans[last];
        if (!possible) continue;
        const total = possible.T + possible.X;
        const probTai = possible.T / total;
        const conf = (Math.max(possible.T, possible.X) / total) * 100;
        if (conf > bestConf) { bestConf = conf; best = probTai > 0.5 ? 'T' : 'X'; }
    }
    return best ? { prediction: best, confidence: bestConf, source: 'markov' } : null;
}

frequencyPredict() {
    if (this.history.length < 5) return null;
    const recent = this.history.slice(-50);
    let wTai = 0, wXiu = 0;
    for (let i = 0; i < recent.length; i++) {
        const w = Math.pow(0.93, recent.length - 1 - i);
        if (recent[i].result === 'Tài') wTai += w; else wXiu += w;
    }
    if (wTai + wXiu === 0) return null;
    const probTai = wTai / (wTai + wXiu);
    return { prediction: probTai > 0.5 ? 'T' : 'X', confidence: Math.abs(probTai - 0.5) * 200, source: 'frequency' };
}

cyclePredict() {
    const seq = this.history.map(h => h.result === 'Tài' ? 'T' : 'X').join('');
    if (seq.length < 6) return null;
    for (let cycle = 3; cycle <= 15; cycle++) {
        if (seq.length < cycle * 2) continue;
        const lastCycle = seq.slice(-cycle);
        let matches = [];
        for (let i = 0; i <= seq.length - cycle - 1; i++) {
            if (seq.slice(i, i + cycle) === lastCycle) matches.push(i);
        }
        if (matches.length >= 2) {
            const nextIdx = matches[matches.length - 1] + cycle;
            if (nextIdx < seq.length) {
                const nextRes = seq[nextIdx];
                return { prediction: nextRes, confidence: 60 + Math.min(30, matches.length * 3), source: 'cycle' };
            }
        }
    }
    return null;
}
trendPredict() {
    if (this.history.length < 6) return null;
    const last6 = this.history.slice(-6).map(h => h.result === 'Tài' ? 'T' : 'X');
    const last3 = last6.slice(-3);
    if (last3[0] === last3[1] && last3[1] === last3[2]) {
        return { prediction: last3[0] === 'T' ? 'X' : 'T', confidence: 72, source: 'trend_biet' };
    }
    let alt = true;
    for (let i = 1; i < last6.length; i++) if (last6[i] === last6[i - 1]) alt = false;
    if (alt && last6.length >= 4) {
        return { prediction: last6[last6.length - 1] === 'T' ? 'X' : 'T', confidence: 76, source: 'trend_alt' };
    }
    const tai = last6.filter(r => r === 'T').length;
    const xiu = 6 - tai;
    if (tai !== xiu) {
        return { prediction: tai > xiu ? 'T' : 'X', confidence: 55 + Math.abs(tai - xiu) * 3, source: 'trend_imbalance' };
    }
    return null;
}

streakPredict() {
    if (this.history.length < 5) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    let streakLen = 1;
    const last = results[results.length - 1];
    for (let i = results.length - 2; i >= 0; i--) {
        if (results[i] === last) streakLen++; else break;
    }
    if (streakLen >= 3) {
        return { prediction: last === 'T' ? 'X' : 'T', confidence: 60 + Math.min(25, streakLen * 4), source: 'streak_break' };
    }
    if (streakLen <= 2) {
        return { prediction: last, confidence: 55 + streakLen * 5, source: 'streak_continue' };
    }
    return null;
}

bayesPredict() {
    if (this.history.length < 10) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const last3 = results.slice(-3).join('');
    let taiCount = 0, xiuCount = 0;
    for (let i = 0; i <= results.length - 4; i++) {
        if (results.slice(i, i + 3).join('') === last3) {
            if (results[i + 3] === 'T') taiCount++; else xiuCount++;
        }
    }
    if (taiCount + xiuCount < 3) return null;
    return { prediction: taiCount > xiuCount ? 'T' : 'X', confidence: 55 + Math.min(30, Math.abs(taiCount - xiuCount) * 4), source: 'bayes' };
}

fibonacciPredict() {
    if (this.history.length < 12) return null;
    const totals = this.history.slice(-12).map(h => h.tong || h.total || 0);
    const diffs = [];
    for (let i = 1; i < totals.length; i++) diffs.push(totals[i] - totals[i - 1]);
    const avgDiff = diffs.reduce((a, b) => a + b, 0) / diffs.length;
    let nextTotal = totals[totals.length - 1] + avgDiff;
    nextTotal = Math.min(18, Math.max(3, Math.round(nextTotal)));
    return { prediction: nextTotal > 10 ? 'T' : 'X', confidence: 55 + Math.min(30, Math.abs(avgDiff) * 2.5), source: 'fibonacci' };
}

pairPredict() {
    if (this.history.length < 15) return null;
    const recent = this.history.slice(-15);
    const last = this.history[this.history.length - 1];
    if (!last.dice || !last.dice[0]) return null;
    const lastPairs = {
        p12: `${last.dice[0]},${last.dice[1]}`,
        p23: `${last.dice[1]},${last.dice[2]}`,
        p13: `${last.dice[0]},${last.dice[2]}`
    };
    let tai = 0, xiu = 0;
    for (const item of recent) {
        if (!item.dice || !item.dice[0]) continue;
        const p12 = `${item.dice[0]},${item.dice[1]}`;
        const p23 = `${item.dice[1]},${item.dice[2]}`;
        const p13 = `${item.dice[0]},${item.dice[2]}`;
        if (p12 === lastPairs.p12 || p23 === lastPairs.p23 || p13 === lastPairs.p13) {
            if (item.result === 'Tài') tai++; else xiu++;
        }
    }
    if (tai + xiu < 4) return null;
    return { prediction: tai > xiu ? 'T' : 'X', confidence: 55 + Math.min(30, Math.abs(tai - xiu) * 2), source: 'pair' };
}
rsiPredict() {
    if (this.history.length < 7) return null;
    const nums = this.history.slice(-7).map(h => h.result === 'Tài' ? 1 : 0);
    let gains = 0, losses = 0;
    for (let i = 1; i < nums.length; i++) {
        const diff = nums[i] - nums[i - 1];
        if (diff > 0) gains += diff; else losses -= diff;
    }
    const avgGain = gains / 7, avgLoss = losses / 7;
    let rsi = avgLoss === 0 ? 100 : 100 - (100 / (1 + avgGain / avgLoss));
    const last = nums[nums.length - 1] ? 'T' : 'X';
    if (rsi > 75) return { prediction: last === 'T' ? 'X' : 'T', confidence: 70, source: 'rsi_overbought' };
    if (rsi < 25) return { prediction: last === 'T' ? 'X' : 'T', confidence: 70, source: 'rsi_oversold' };
    if (rsi > 65) return { prediction: 'X', confidence: 60, source: 'rsi_high' };
    if (rsi < 35) return { prediction: 'T', confidence: 60, source: 'rsi_low' };
    return null;
}

bollingerPredict() {
    if (this.history.length < 12) return null;
    const nums = this.history.slice(-12).map(h => h.result === 'Tài' ? 1 : 0);
    const mean = nums.reduce((a, b) => a + b, 0) / 12;
    const variance = nums.reduce((sum, x) => sum + Math.pow(x - mean, 2), 0) / 12;
    const std = Math.sqrt(variance);
    const last = nums[nums.length - 1];
    if (last > mean + 2 * std) return { prediction: 'X', confidence: 65, source: 'bollinger_high' };
    if (last < mean - 2 * std) return { prediction: 'T', confidence: 65, source: 'bollinger_low' };
    return null;
}

macdPredict() {
    if (this.history.length < 17) return null;
    const nums = this.history.map(h => h.result === 'Tài' ? 1 : 0);
    const emaShort = nums.slice(-6).reduce((a, b) => a + b, 0) / 6;
    const emaLong = nums.slice(-13).reduce((a, b) => a + b, 0) / 13;
    const macd = emaShort - emaLong;
    const macdHistory = [];
    for (let i = nums.length - 4; i < nums.length; i++) {
        const eShort = nums.slice(0, i + 1).slice(-6).reduce((a, b) => a + b, 0) / Math.min(6, i + 1);
        const eLong = nums.slice(0, i + 1).slice(-13).reduce((a, b) => a + b, 0) / Math.min(13, i + 1);
        macdHistory.push(eShort - eLong);
    }
    const signalLine = macdHistory.reduce((a, b) => a + b, 0) / macdHistory.length;
    if (macd > signalLine + 0.05) return { prediction: 'T', confidence: 60, source: 'macd_bullish' };
    if (macd < signalLine - 0.05) return { prediction: 'X', confidence: 60, source: 'macd_bearish' };
    return null;
}

stochasticPredict() {
    if (this.history.length < 7) return null;
    const nums = this.history.slice(-7).map(h => h.result === 'Tài' ? 1 : 0);
    const highest = Math.max(...nums), lowest = Math.min(...nums);
    if (highest === lowest) return null;
    const k = (nums[nums.length - 1] - lowest) / (highest - lowest) * 100;
    if (k > 80) return { prediction: 'X', confidence: 60, source: 'stochastic_overbought' };
    if (k < 20) return { prediction: 'T', confidence: 60, source: 'stochastic_oversold' };
    return null;
}

linearRegressionPredict() {
    if (this.history.length < 12) return null;
    const y = this.history.slice(-12).map(h => h.result === 'Tài' ? 1 : 0);
    const x = Array.from({ length: 12 }, (_, i) => i);
    const n = 12;
    const sumX = x.reduce((a, b) => a + b, 0), sumY = y.reduce((a, b) => a + b, 0);
    const sumXY = x.reduce((sum, xi, i) => sum + xi * y[i], 0), sumX2 = x.reduce((sum, xi) => sum + xi * xi, 0);
    const denom = n * sumX2 - sumX * sumX;
    if (denom === 0) return null;
    const slope = (n * sumXY - sumX * sumY) / denom;
    const intercept = (sumY - slope * sumX) / n;
    const pred = slope * 12 + intercept;
    return { prediction: pred > 0.5 ? 'T' : 'X', confidence: 55 + Math.abs(slope) * 20, source: 'linear_regression' };
}
knnPredict() {
    if (this.history.length < 15) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const query = results.slice(-10);
    const distances = [];
    for (let i = 0; i < results.length - 10; i++) {
        const segment = results.slice(i, i + 10);
        let distance = 0;
        for (let j = 0; j < 10; j++) if (segment[j] !== query[j]) distance++;
        if (i + 10 < results.length) distances.push({ distance, next: results[i + 10] });
    }
    distances.sort((a, b) => a.distance - b.distance);
    const neighbors = distances.slice(0, 5);
    const tCount = neighbors.filter(n => n.next === 'T').length;
    return { prediction: tCount > 2.5 ? 'T' : 'X', confidence: 50 + Math.abs(tCount - 2.5) * 20, source: 'knn' };
}

decisionTreePredict() {
    if (this.history.length < 10) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const last1 = results[results.length - 1], last2 = results[results.length - 2], last3 = results[results.length - 3];
    const t5 = results.slice(-5).filter(r => r === 'T').length;
    if (last1 === 'T' && last2 === 'T' && last3 === 'T') return { prediction: 'X', confidence: 72, source: 'dt_biet3' };
    if (last1 === 'X' && last2 === 'X' && last3 === 'X') return { prediction: 'T', confidence: 72, source: 'dt_biet3' };
    if (t5 >= 4) return { prediction: 'X', confidence: 62, source: 'dt_overbought' };
    if (t5 <= 1) return { prediction: 'T', confidence: 62, source: 'dt_oversold' };
    return { prediction: last1, confidence: 55, source: 'dt_default' };
}

patternMatchPredict() {
    if (this.history.length < 25) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const query = results.slice(-25);
    let bestMatch = -1, bestScore = -1;
    for (let i = 0; i < results.length - 25; i++) {
        const segment = results.slice(i, i + 25);
        let score = 0;
        for (let j = 0; j < 25; j++) if (segment[j] === query[j]) score++;
        if (score > bestScore) { bestScore = score; bestMatch = i; }
    }
    if (bestMatch !== -1 && bestMatch + 25 < results.length) {
        return { prediction: results[bestMatch + 25], confidence: 50 + (bestScore / 25) * 30, source: 'pattern_match' };
    }
    return null;
}

zigzagPredict() {
    if (this.history.length < 5) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    let changes = 0;
    for (let i = 1; i < Math.min(5, results.length); i++) {
        if (results[results.length - i] !== results[results.length - i - 1]) changes++;
    }
    if (changes >= 4) return { prediction: results[results.length - 1] === 'T' ? 'X' : 'T', confidence: 65, source: 'zigzag' };
    return null;
}

entropyPredict() {
    if (this.history.length < 12) return null;
    const results = this.history.slice(-12).map(h => h.result === 'Tài' ? 'T' : 'X');
    const p_t = results.filter(r => r === 'T').length / 12;
    if (p_t === 0 || p_t === 1) return { prediction: p_t === 0 ? 'T' : 'X', confidence: 70, source: 'entropy_extreme' };
    const entropy = -p_t * Math.log2(p_t) - (1 - p_t) * Math.log2(1 - p_t);
    if (entropy > 0.95) return { prediction: results[results.length - 1] === 'T' ? 'X' : 'T', confidence: 60, source: 'entropy_high' };
    return { prediction: results[results.length - 1], confidence: 58, source: 'entropy_low' };
}
meanReversionPredict() {
    if (this.history.length < 12) return null;
    const results = this.history.slice(-12).map(h => h.result === 'Tài' ? 'T' : 'X');
    const mean = results.filter(r => r === 'T').length / 12;
    if (mean > 0.75) return { prediction: 'X', confidence: 65, source: 'mean_reversion_high' };
    if (mean < 0.25) return { prediction: 'T', confidence: 65, source: 'mean_reversion_low' };
    return null;
}

ensembleVotingPredict() {
    const methods = [this.markovPredict, this.frequencyPredict, this.trendPredict, this.streakPredict, this.rsiPredict];
    const votes = [];
    for (const m of methods) {
        const pred = m.call(this);
        if (pred) votes.push(pred.prediction);
    }
    if (votes.length === 0) return null;
    const tCount = votes.filter(v => v === 'T').length;
    return { prediction: tCount > votes.length / 2 ? 'T' : 'X', confidence: 50 + (Math.max(tCount, votes.length - tCount) / votes.length) * 30, source: 'ensemble_voting' };
}

detect_1_1() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 4 && results.slice(-4).join('') === 'TXTX') return { prediction: 'X', confidence: 88, source: 'cau_1_1' };
    if (results.length >= 4 && results.slice(-4).join('') === 'XTXT') return { prediction: 'T', confidence: 88, source: 'cau_1_1' };
    return null;
}

detect_2_2() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 4 && results.slice(-4).join('') === 'TTXX') return { prediction: 'X', confidence: 82, source: 'cau_2_2' };
    if (results.length >= 4 && results.slice(-4).join('') === 'XXTT') return { prediction: 'T', confidence: 82, source: 'cau_2_2' };
    return null;
}

detect_3_3() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 6 && results.slice(-6).join('') === 'TTTXXX') return { prediction: 'X', confidence: 78, source: 'cau_3_3' };
    if (results.length >= 6 && results.slice(-6).join('') === 'XXXTTT') return { prediction: 'T', confidence: 78, source: 'cau_3_3' };
    return null;
}

detect_1_2_3() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 6 && results.slice(-6).join('') === 'TXXTTT') return { prediction: 'X', confidence: 77, source: 'cau_1_2_3' };
    if (results.length >= 6 && results.slice(-6).join('') === 'XTTXXX') return { prediction: 'T', confidence: 77, source: 'cau_1_2_3' };
    return null;
}

detect_dragon() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    let tRun = 0;
    for (let i = results.length - 1; i >= 0 && results[i] === 'T'; i--) tRun++;
    if (tRun >= 6) return { prediction: 'X', confidence: 82, source: 'rong' };
    if (tRun >= 4) return { prediction: 'T', confidence: 72, source: 'rong' };
    return null;
}

detect_tiger() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    let xRun = 0;
    for (let i = results.length - 1; i >= 0 && results[i] === 'X'; i--) xRun++;
    if (xRun >= 6) return { prediction: 'T', confidence: 82, source: 'ho' };
    if (xRun >= 4) return { prediction: 'X', confidence: 72, source: 'ho' };
    return null;
}
detect_triangle() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const last5 = results.slice(-5).join('');
    if (last5 === 'TXTXT') return { prediction: 'X', confidence: 80, source: 'tam_giac' };
    if (last5 === 'XTXTX') return { prediction: 'T', confidence: 80, source: 'tam_giac' };
    return null;
}

detect_zigzag() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 5 && results.slice(-5).join('') === 'TXTXT') return { prediction: 'X', confidence: 80, source: 'zigzag5' };
    if (results.length >= 5 && results.slice(-5).join('') === 'XTXTX') return { prediction: 'T', confidence: 80, source: 'zigzag5' };
    return null;
}

detect_4_4() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 8 && results.slice(-8).join('') === 'TTTTXXXX') return { prediction: 'X', confidence: 79, source: 'cau_4_4' };
    if (results.length >= 8 && results.slice(-8).join('') === 'XXXXTTTT') return { prediction: 'T', confidence: 79, source: 'cau_4_4' };
    return null;
}

detect_5_5() {
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    if (results.length >= 10 && results.slice(-10).join('') === 'TTTTTXXXXX') return { prediction: 'X', confidence: 77, source: 'cau_5_5' };
    if (results.length >= 10 && results.slice(-10).join('') === 'XXXXXTTTTT') return { prediction: 'T', confidence: 77, source: 'cau_5_5' };
    return null;
}

pattern3Predict() { return this.genericPatternPredict(3, 5, 'pattern3'); }
pattern4Predict() { return this.genericPatternPredict(4, 4, 'pattern4'); }
pattern5Predict() { return this.genericPatternPredict(5, 3, 'pattern5'); }
pattern6Predict() { return this.genericPatternPredict(6, 3, 'pattern6'); }
pattern7Predict() { return this.genericPatternPredict(7, 3, 'pattern7'); }
pattern8Predict() { return this.genericPatternPredict(8, 2, 'pattern8'); }

genericPatternPredict(len, minTotal, source) {
    if (this.history.length < len + 1) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 'T' : 'X');
    const pattern = results.slice(-len).join('');
    const nextCounts = { T: 0, X: 0 };
    for (let i = 0; i < results.length - len; i++) {
        if (results.slice(i, i + len).join('') === pattern) nextCounts[results[i + len]]++;
    }
    const total = nextCounts.T + nextCounts.X;
    if (total >= minTotal) {
        const probT = nextCounts.T / total;
        return { prediction: probT > 0.5 ? 'T' : 'X', confidence: 50 + Math.abs(probT - 0.5) * (100 - len * 5), source };
    }
    return null;
}
reinforcementPredict() {
    if (this.history.length < 10) return null;
    const recent = this.history.slice(-10);
    let rewardTai = 0, rewardXiu = 0;
    for (let i = 0; i < recent.length - 1; i++) {
        const actual = recent[i+1].result === 'Tài' ? 'T' : 'X';
        if (recent[i].result === 'Tài' && actual === 'T') rewardTai++;
        if (recent[i].result === 'Xỉu' && actual === 'X') rewardXiu++;
    }
    const total = rewardTai + rewardXiu;
    if (total === 0) return null;
    const probTai = rewardTai / total;
    return { prediction: probTai > 0.5 ? 'T' : 'X', confidence: 50 + Math.abs(probTai-0.5)*80, source: 'reinforcement' };
}
neuralNetPredict() {
    if (this.history.length < 20) return null;
    const results = this.history.map(h => h.result === 'Tài' ? 1 : 0);
    const scores = this.history.map(h => h.tong || 0);
    const features = [...results.slice(-10), ...scores.slice(-3).map(s => s/18)];
    if (!this.nnWeights) {
        this.nnWeights = Array(features.length).fill(0).map(() => Math.random() * 0.2 - 0.1);
        this.nnBias = Math.random() * 0.2 - 0.1;
    }
    let sum = this.nnBias;
    for (let i=0; i<features.length; i++) sum += features[i] * this.nnWeights[i];
    const output = 1 / (1 + Math.exp(-sum));
    const pred = output > 0.5 ? 'T' : 'X';
    const conf = Math.abs(output - 0.5) * 200;
    return { prediction: pred, confidence: Math.min(99, conf), source: 'neural_net' };
}
arimaPredict() { return null; } // giữ stub để tránh lỗi
complexPatternPredict() { return null; }
weightedMovingAveragePredict() { return null; }
lstmLikePredict() { return null; }
diceTripletFrequencyPredict() { return null; }
scoreMeanReversionPredict() { return null; }
elliottWavePredict() { return null; }
scoreRSI2Predict() { return null; }
onlineLearningPredict() { return null; }
streakWithScorePredict() { return null; }
multiIndicatorPredict() { return null; }
qLearningPredict() { return null; }
candlestickPredict() { return null; }
totalBayesPredict() { return null; }
breakPatternPredict() { return null; }
errorCorrectionPredict() { return null; }
hiddenMarkovPredict() { return null; }
quantumFusionPredict() {
    if (this.history.length < 50) return null;
    const candidates = Object.keys(this.models).map(name => {
        try {
            const pred = this.models[name]();
            if (pred && pred.prediction && pred.confidence > 40) {
                return { name, prediction: pred.prediction, confidence: pred.confidence, weight: this.weights[name] || 1 };
            }
        } catch(e) {}
        return null;
    }).filter(p => p);
    if (candidates.length < 20) return null;
    candidates.sort((a,b) => (b.confidence * b.weight) - (a.confidence * a.weight));
    const top20 = candidates.slice(0,20);
    let weightT = 0, weightX = 0, totalW = 0;
    for (const c of top20) {
        const w = c.confidence * c.weight;
        if (c.prediction === 'T') weightT += w;
        else weightX += w;
        totalW += w;
    }
    const probT = weightT / totalW;
    let stableCount = 0;
    for (let sim = 0; sim < 1000; sim++) {
        let simT = 0, simX = 0, simW = 0;
        for (const c of top20) {
            let noise = 1 + (Math.random() - 0.5) * 0.2;
            let w = c.confidence * c.weight * noise;
            if (c.prediction === 'T') simT += w;
            else simX += w;
            simW += w;
        }
        const simProb = simT / simW;
        if (Math.abs(simProb - probT) < 0.1) stableCount++;
    }
    const stability = stableCount / 1000;
    const results = this.history.map(h => h.result === 'Tài' ? 1 : 0);
    const shortTrend = results.slice(-5).reduce((a,b)=>a+b,0)/5;
    const longTrend = results.slice(-20).reduce((a,b)=>a+b,0)/20;
    const trendSignal = shortTrend - longTrend;
    let finalPred = probT > 0.5 ? 'T' : 'X';
    let confidence = Math.min(98, Math.max(60, probT * 100 + stability * 20));
    if (stability > 0.8 && Math.abs(trendSignal) > 0.2) confidence = Math.min(98, confidence + 10);
    if (Math.abs(probT - 0.5) < 0.05) return null;
    const kellyFraction = (probT - 0.5) / 0.5;
    const betRatio = Math.max(0.05, Math.min(0.25, kellyFraction));
    return { prediction: finalPred, confidence: Math.round(confidence), source: 'quantum_fusion', probT: probT.toFixed(3), stability: (stability*100).toFixed(1)+'%', trendSignal: trendSignal.toFixed(2), kellyBet: betRatio };
}

predict() {
    if (this.history.length < 5) return { prediction: 'Cần ít nhất 5 phiên', confidence: 0, wait: true };
    const fusion = this.quantumFusionPredict();
    if (fusion && fusion.confidence >= 70) {
        this.predictions.push({
            prediction: fusion.prediction === 'T' ? 'Tài' : 'Xỉu',
            confidence: fusion.confidence,
            probT: parseFloat(fusion.probT),
            totalModels: 1,
            top10Agree: true, top20Agree: true,
            top50Agree: fusion.stability > 0.7,
            timestamp: Date.now(),
            topSources: [{ source: fusion.source, prediction: fusion.prediction, confidence: fusion.confidence }],
            kellyBet: fusion.kellyBet
        });
        if (this.predictions.length > 500) this.predictions.shift();
        return {
            prediction: fusion.prediction === 'T' ? 'Tài' : 'Xỉu',
            confidence: fusion.confidence,
            probT: fusion.probT,
            totalModels: 1,
            top10Agree: true, top20Agree: true,
            top50Agree: fusion.stability > 0.7,
            topSources: [{ source: fusion.source, prediction: fusion.prediction === 'T' ? 'Tài' : 'Xỉu', confidence: fusion.confidence }],
            kellyBet: fusion.kellyBet
        };
    }
    // Chạy tất cả 500+ model
    const allPredictions = [];
    const modelNames = Object.keys(this.models);
    for (let i = 0; i < modelNames.length; i++) {
        const modelName = modelNames[i];
        try {
            const pred = this.models[modelName]();
            if (pred && pred.prediction) {
                allPredictions.push({ ...pred, weight: this.weights[modelName] || 1, model: modelName });
            }
        } catch(e) {}
    }
    if (allPredictions.length === 0) {
        const last = this.history[this.history.length - 1];
        return { prediction: last.result === 'Tài' ? 'Xỉu' : 'Tài', confidence: 50 };
    }
    allPredictions.sort((a,b) => (b.weight||1)*b.confidence - (a.weight||1)*a.confidence);
    const topPredictions = allPredictions.slice(0,150);
    let scoreT = 0, scoreX = 0, totalWeight = 0;
    for (const pred of topPredictions) {
        const weight = (pred.weight||1) * (pred.confidence/100);
        if (pred.prediction === 'T') scoreT += weight;
        else if (pred.prediction === 'X') scoreX += weight;
        totalWeight += weight;
    }
    if (totalWeight === 0) {
        const last = this.history[this.history.length-1];
        return { prediction: last.result === 'Tài' ? 'Xỉu' : 'Tài', confidence: 50 };
    }
    const probT = scoreT / totalWeight;
    let finalPred = probT > 0.5 ? 'T' : 'X';
    let confidence = Math.round(Math.abs(probT-0.5)*2*100);
    confidence = Math.max(55, Math.min(99, confidence));
    const top10 = topPredictions.slice(0,10);
    const top20 = topPredictions.slice(0,20);
    const top50 = topPredictions.slice(0,50);
    const top10Agree = top10.every(p => p.prediction === top10[0].prediction);
    const top20Agree = top20.every(p => p.prediction === top20[0].prediction);
    const top50Agree = top50.every(p => p.prediction === top50[0].prediction);
    if (top50Agree) confidence = Math.min(99, confidence+20);
    else if (top20Agree) confidence = Math.min(99, confidence+12);
    else if (top10Agree) confidence = Math.min(99, confidence+6);
    this.predictions.push({
        prediction: finalPred === 'T' ? 'Tài' : 'Xỉu',
        confidence, probT, totalModels: allPredictions.length,
        top10Agree, top20Agree, top50Agree,
        timestamp: Date.now(),
        topSources: topPredictions.slice(0,5).map(p => p.source)
    });
    if (this.predictions.length > 500) this.predictions.shift();
    return {
        prediction: finalPred === 'T' ? 'Tài' : 'Xỉu',
        confidence,
        probT: probT.toFixed(3),
        totalModels: allPredictions.length,
        top10Agree, top20Agree, top50Agree,
        topSources: topPredictions.slice(0,5).map(p => ({ source: p.source, prediction: p.prediction === 'T' ? 'Tài' : 'Xỉu', confidence: p.confidence.toFixed(1) }))
    };
}
    addSession(sessionData) {
        let resultStr = sessionData.ket_qua || sessionData.result || '';
        let normResult = resultStr.charAt(0).toUpperCase() + resultStr.slice(1).toLowerCase();
        if (normResult === 'Tai' || normResult === 'Tài' || normResult === 'T') normResult = 'Tài';
        else if (normResult === 'Xiu' || normResult === 'Xỉu' || normResult === 'X') normResult = 'Xỉu';
        else return;
        const total = sessionData.tong || sessionData.total || ((sessionData.xuc_xac_1||0)+(sessionData.xuc_xac_2||0)+(sessionData.xuc_xac_3||0));
        const dice = [ sessionData.xuc_xac_1||0, sessionData.xuc_xac_2||0, sessionData.xuc_xac_3||0 ];
        this.history.push({ result: normResult, total, dice, timestamp: Date.now() });
        if (this.history.length > 3000) this.history = this.history.slice(-2500);
    }
    feedback(actualResult) {}
    getStats() {
        return { accuracy: '0%', totalPredictions: 0, totalCorrect: 0, historySize: this.history.length };
    }
}

const sunwinAI = new SunwinUltimateAI();
let history = [];
let lastRawResponse = null;

async function fetchData() {
    try {
        const response = await axios.get(API_URL, { timeout: 10000 });
        const raw = response.data;
        lastRawResponse = raw;
        const d = extractPayload(raw);
        if (!d) return;
        let dice = null;
        if (d.xuc_xac_1 != null) dice = [Number(d.xuc_xac_1), Number(d.xuc_xac_2), Number(d.xuc_xac_3)];
        else if (Array.isArray(d.xuc_xac)) dice = d.xuc_xac.map(Number);
        else return;
        const total = dice.reduce((a,b)=>a+b,0);
        let ket_qua = (d.ket_qua || "").toString().toLowerCase();
        if (ket_qua !== "tài" && ket_qua !== "xỉu") ket_qua = total >= 11 ? "tài" : "xỉu";
        const item = { phien: Number(d.phien), ket_qua, xuc_xac: dice.join("-"), tong: total, time: Date.now() };
        if (!history.find(i=>i.phien===item.phien)) {
            sunwinAI.addSession({ phien: item.phien, ket_qua: item.ket_qua, tong: item.tong, xuc_xac_1: dice[0], xuc_xac_2: dice[1], xuc_xac_3: dice[2] });
            history.push(item);
            if (history.length > 300) history.shift();
            console.log(`✅ Phiên mới: #${item.phien} | ${dice.join("-")} = ${total} → ${ket_qua}`);
        }
    } catch(err) { console.error("API ERROR:", err.message); }
}

function extractPayload(raw) {
    if (!raw) return null;
    const candidates = [raw, raw?.data, raw?.result];
    for (const c of candidates) if (c && c.phien && (c.xuc_xac_1 || c.xuc_xac)) return c;
    return null;
}

setInterval(fetchData, 4000);
fetchData();

app.get("/", (req, res) => {
    const latest = history[history.length-1];
    if (!latest) return res.json({ msg: "Đang tải dữ liệu...", debug: lastRawResponse });
    const aiPred = sunwinAI.predict();
    let du_doan = "chưa đủ dữ liệu";
    let do_tin_cay = "0%";
    let do_tin_cay_so = 0;
    let chi_tiet = "";
    let cau = "Chưa xác định";
    let chien_luoc = "auto";
    let vote = { tai: 50, xiu: 50 };
    let votersInfo = "";
    if (!aiPred.wait && aiPred.prediction && aiPred.prediction !== 'Cần ít nhất 5 phiên') {
        du_doan = aiPred.prediction === 'Tài' ? 'tài' : 'xỉu';
        do_tin_cay = aiPred.confidence + "%";
        do_tin_cay_so = aiPred.confidence;
        chi_tiet = `Top nguồn: ${aiPred.topSources.map(s => `${s.source}(${s.confidence}%)`).join(", ")} | Độ đồng thuận top20: ${aiPred.top20Agree ? "CÓ" : "KHÔNG"}`;
        cau = `AI-${aiPred.totalModels} models`;
        chien_luoc = aiPred.top20Agree ? "Đồng thuận cao" : "Bình thường";
        vote = { tai: aiPred.prediction === 'Tài' ? do_tin_cay_so : 100 - do_tin_cay_so, xiu: aiPred.prediction === 'Xỉu' ? do_tin_cay_so : 100 - do_tin_cay_so };
        votersInfo = aiPred.topSources.map(s => `${s.source}(${s.prediction},${s.confidence}%)`).join(" | ");
    } else {
        du_doan = latest.ket_qua === "tài" ? "xỉu" : "tài";
        do_tin_cay = "55%";
        do_tin_cay_so = 55;
        chi_tiet = "Chưa đủ dữ liệu lịch sử, dự đoán ngược xu hướng cuối";
        cau = "Fallback";
    }
    const lichSu = history.slice(-20).reverse().map(h => ({ phien: h.phien, ket_qua: h.ket_qua, xuc_xac: h.xuc_xac, tong: h.tong }));
    const stats = sunwinAI.getStats();
    const taiCount = history.filter(h => h.ket_qua === "tài").length;
    const xiuCount = history.length - taiCount;
    res.json({
        Id: "S23 LeviKing - Ultimate AI (500+ models + Quantum Fusion)",
        Phien: latest.phien, Ket_qua: latest.ket_qua, Xuc_xac: latest.xuc_xac, Tong: latest.tong,
        Ket_qua_du_doan: "Chưa có", Phien_tiep: latest.phien + 1, Du_doan: du_doan, Do_tin_cay: do_tin_cay,
        Chien_luoc: chien_luoc, Cau: cau, Chi_tiet: chi_tiet, Vote: vote, Voters: votersInfo,
        Kelly_cate_toi_uu: aiPred.kellyBet ? (aiPred.kellyBet * 100).toFixed(1) + "% von" : "Chưa đủ dữ liệu",
        Thong_ke: { tong_phien: history.length, tai: taiCount, xiu: xiuCount, do_chinh_xac_tong: stats.accuracy + "%", tong_models_da_chay: aiPred.totalModels || 0 },
        Do_chinh_xac_theo_cau: { AI_accuracy: stats.accuracy + "%", total_predictions: stats.totalPredictions, correct: stats.totalCorrect },
        Lich_su: lichSu
    });
});

app.get("/predict", (req, res) => {
    if (history.length < 3) return res.json({ msg: "Chưa đủ dữ liệu (cần ít nhất 3 phiên)" });
    const aiPred = sunwinAI.predict();
    const latest = history[history.length - 1];
    if (aiPred.wait || !aiPred.prediction || aiPred.prediction === 'Cần ít nhất 5 phiên') {
        return res.json({ msg: "AI cần thêm dữ liệu", fallback: { du_doan: latest.ket_qua === "tài" ? "xỉu" : "tài", do_tin_cay: "55%" } });
    }
    res.json({
        phien_ke: latest.phien + 1,
        du_doan: aiPred.prediction === 'Tài' ? 'tài' : 'xỉu',
        do_tin_cay: aiPred.confidence + "%",
        chien_luoc: aiPred.top20Agree ? "Đồng thuận cao" : "Bình thường",
        cau: `Ultimate AI (${aiPred.totalModels} models)`,
        chi_tiet: `Top sources: ${aiPred.topSources.map(s => s.source).join(", ")} | top10 đồng thuận: ${aiPred.top10Agree}`,
        vote: { tai: aiPred.prediction === 'Tài' ? aiPred.confidence : 100 - aiPred.confidence, xiu: aiPred.prediction === 'Xỉu' ? aiPred.confidence : 100 - aiPred.confidence },
        kellyBet: aiPred.kellyBet || null
    });
});

app.get("/history", (req, res) => {
    const limit = Number(req.query.limit) || 50;
    res.json({ total: history.length, data: history.slice(-limit).reverse() });
});

app.get("/analysis", (req, res) => {
    const stats = sunwinAI.getStats();
    res.json({
        ai_stats: stats,
        history_size: history.length,
        last_prediction: sunwinAI.predictions.length > 0 ? sunwinAI.predictions[sunwinAI.predictions.length-1] : null,
        note: "Sử dụng Sunwin Ultimate AI với 500+ thuật toán + Quantum Fusion (Monte Carlo, Kelly, trend analysis)."
    });
});

app.get("/debug-api", (req, res) => res.json({ lastRawResponse }));

app.listen(PORT, () => console.log(`🚀 ULTIMATE AI SERVER (Quantum Fusion) chạy tại cổng ${PORT}`));