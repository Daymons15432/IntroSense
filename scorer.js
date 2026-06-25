const fs = require('fs');
const path = require('path');

class IntroScorer {
  constructor(modelPath) {
    const raw = fs.readFileSync(path.resolve(modelPath), 'utf-8');
    const p = JSON.parse(raw);

    this.vocab = p.vocabulary;
    this.idf = p.idf;
    this.coef = p.coef;
    this.intercept = p.intercept;
    this.params = p.params;

    this.vocabSize = Object.keys(this.vocab).length;
  }

  preprocess(text) {
    let s = String(text).toLowerCase();
    s = s.replace(/https?:\/\/\S+/g, '');       // strip URLs
    s = s.replace(/@\w+/g, '');                  // strip @mentions
    s = s.replace(/[^\w\s]/g, '');               // strip punctuation
    s = s.replace(/\d+/g, '');                   // strip digits
    s = s.replace(/\s+/g, ' ').trim();           // collapse spaces
    return s;
  }

  _tokenize(text) {
    const words = text.split(/\s+/).filter(w => w.length >= 2);
    const tokens = [];

    // unigrams
    for (const w of words) tokens.push(w);

    // bigrams (if ngram_range covers (1,2))
    for (let i = 0; i < words.length - 1; i++) {
      tokens.push(words[i] + ' ' + words[i + 1]);
    }

    return tokens;
  }

  _tfidfTransform(tokens) {
    const counts = {};
    for (const t of tokens) {
      if (Object.prototype.hasOwnProperty.call(this.vocab, t)) {
        counts[t] = (counts[t] || 0) + 1;
      }
    }

    const vec = new Float64Array(this.vocabSize);
    for (const [term, tf] of Object.entries(counts)) {
      const idx = this.vocab[term];
      vec[idx] = (1 + Math.log(tf)) * this.idf[idx];
    }

    let sqSum = 0;
    for (let i = 0; i < this.vocabSize; i++) {
      sqSum += vec[i] * vec[i];
    }
    const norm = Math.sqrt(sqSum);
    if (norm > 1e-12) {
      for (let i = 0; i < this.vocabSize; i++) {
        vec[i] /= norm;
      }
    }

    return vec;
  }

  _sigmoid(z) {
    if (z > 0) {
      return 1 / (1 + Math.exp(-z));
    }
    // numerically stable for large negative z
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }

  /**
   * Returns probability that text is an introduction [0 – 1]
   */
  getProbability(text) {
    const clean = this.preprocess(text);
    const tokens = this._tokenize(clean);
    const vec = this._tfidfTransform(tokens);

    // decision function: dot(vec, coef) + intercept
    let score = this.intercept[0] || this.intercept;
    for (let i = 0; i < this.vocabSize; i++) {
      score += this.coef[i] * vec[i];
    }

    return this._sigmoid(score);
  }

  /**
   * Boolean prediction: true = introduction, false = not introduction
   */
  isIntroduction(text) {
    return this.getProbability(text) > 0.5;
  }
}

module.exports = { IntroScorer };
