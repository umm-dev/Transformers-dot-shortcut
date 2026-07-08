ObjC.import("Foundation");

function run(input, parameters) {
  try {
    const request = normalizeRequest(input);
    const result = handleRequest(request);
    return JSON.stringify({
      ok: true,
      ...result,
    });
  } catch (error) {
    return JSON.stringify({
      ok: false,
      error: String(error && error.message ? error.message : error),
      stack: String(error && error.stack ? error.stack : ""),
    });
  }
}

function normalizeRequest(input) {
  let raw = ObjC.deepUnwrap(input);
  if (Array.isArray(raw) && raw.length === 1) {
    raw = raw[0];
  }
  if (raw == null || raw === "") {
    return {};
  }
  if (typeof raw === "string") {
    try {
      return JSON.parse(raw);
    } catch (_error) {
      return {
        mode: "train",
        data: raw,
      };
    }
  }
  return raw;
}

function handleRequest(request) {
  const mode = String(request.mode || "inspect");
  const config = sanitizeConfig(request.config || {});
  if (mode === "train") {
    return handleTrain(request, config);
  }
  if (mode === "infer") {
    return handleInfer(request, config);
  }
  if (mode === "generate") {
    return handleGenerate(request, config);
  }
  if (mode === "load" || mode === "inspect") {
    return handleInspect(request, config, mode);
  }
  if (mode === "save") {
    return handleSave(request, config);
  }
  throw new Error("Unsupported mode: " + mode);
}

function sanitizeConfig(config) {
  const defaults = {
    block_size: 16,
    n_layer: 1,
    n_head: 1,
    n_embd: 16,
    ff_hidden: 64,
    batch_size: 1,
    learning_rate: 0.01,
    train_steps: 200,
    sample_length: 64,
    top_k: 5,
    grad_clip: 1.0,
    seed: 1337,
    beta1: 0.9,
    beta2: 0.999,
    eps: 1e-8,
    temperature: 1.0,
  };

  const cfg = { ...defaults };
  const warnings = [];
  const ints = [
    "block_size",
    "n_layer",
    "n_head",
    "n_embd",
    "ff_hidden",
    "batch_size",
    "train_steps",
    "sample_length",
    "top_k",
    "seed",
  ];
  const floats = [
    "learning_rate",
    "grad_clip",
    "beta1",
    "beta2",
    "eps",
    "temperature",
  ];

  for (const key of ints) {
    if (config[key] != null && config[key] !== "") {
      const parsed = parseInt(config[key], 10);
      if (!Number.isNaN(parsed)) {
        cfg[key] = parsed;
      }
    }
  }
  for (const key of floats) {
    if (config[key] != null && config[key] !== "") {
      const parsed = Number(config[key]);
      if (!Number.isNaN(parsed)) {
        cfg[key] = parsed;
      }
    }
  }

  cfg.block_size = clamp(cfg.block_size, 4, 64);
  cfg.n_embd = clamp(cfg.n_embd, 4, 64);
  cfg.ff_hidden = clamp(cfg.ff_hidden, 8, 256);
  cfg.train_steps = clamp(cfg.train_steps, 1, 1000);
  cfg.sample_length = clamp(cfg.sample_length, 1, 256);
  cfg.top_k = clamp(cfg.top_k, 1, 16);
  cfg.learning_rate = clamp(cfg.learning_rate, 0.0001, 0.2);
  cfg.grad_clip = clamp(cfg.grad_clip, 0.1, 10.0);
  cfg.temperature = clamp(cfg.temperature, 0.01, 10.0);

  if (cfg.n_layer !== 1) {
    warnings.push("v1 currently clamps n_layer to 1.");
    cfg.n_layer = 1;
  }
  if (cfg.n_head !== 1) {
    warnings.push("v1 currently clamps n_head to 1.");
    cfg.n_head = 1;
  }
  if (cfg.batch_size !== 1) {
    warnings.push("v1 currently clamps batch_size to 1.");
    cfg.batch_size = 1;
  }

  cfg.warnings = warnings;
  return cfg;
}

function handleTrain(request, config) {
  const data = String(request.data || "");
  validateCorpus(data, config);

  const checkpointState = request.checkpoint ? deserializeCheckpoint(request.checkpoint) : null;
  const state = checkpointState ? hydrateState(checkpointState, config) : initializeStateFromData(data, config);
  if (checkpointState && checkpointState.corpus && checkpointState.corpus.data && !request.data) {
    request.data = checkpointState.corpus.data;
  }

  const tokens = encodeText(state, String(request.data || state.corpus.data || ""));
  if (tokens.length < state.config.block_size + 1) {
    throw new Error("Corpus must contain at least block_size + 1 characters.");
  }

  const losses = [];
  for (let step = 0; step < state.config.train_steps; step += 1) {
    const batch = sampleTrainingWindow(tokens, state);
    const trainResult = trainStep(state, batch.x, batch.y);
    losses.push(trainResult.loss);
    state.meta.last_loss = trainResult.loss;
    state.meta.last_training_example = decodeTokens(state, batch.x);
    state.meta.last_target_example = decodeTokens(state, batch.y);
  }

  const checkpoint = serializeCheckpoint(state, request.data || state.corpus.data || "");
  const preview = generateFromState(state, state.meta.last_training_example || data.slice(0, state.config.block_size), state.config.sample_length, state.config.top_k, true);

  return {
    mode: "train",
    checkpoint,
    summary: makeSummary(state, {
      trained_steps: state.optimizer.step,
      final_loss: state.meta.last_loss,
      preview_text: preview.generated_text,
      used_context: preview.used_context,
      loss_curve_head: losses.slice(0, 5),
      loss_curve_tail: losses.slice(-5),
    }),
    final_loss: state.meta.last_loss,
    trained_steps: state.optimizer.step,
    preview_text: preview.generated_text,
    used_context: preview.used_context,
    warnings: state.config.warnings,
  };
}

function handleInfer(request, config) {
  const state = loadStateForInference(request, config);
  const prompt = String(request.prompt || "");
  const result = inferNext(state, prompt, state.config.top_k);
  return {
    mode: "infer",
    checkpoint: serializeCheckpoint(state, state.corpus.data || ""),
    summary: makeSummary(state, result),
    ...result,
    warnings: state.config.warnings,
  };
}

function handleGenerate(request, config) {
  const state = loadStateForInference(request, config);
  const prompt = String(request.prompt || "");
  const result = generateFromState(
    state,
    prompt,
    request.config && request.config.sample_length ? sanitizeConfig(request.config).sample_length : state.config.sample_length,
    state.config.top_k,
    true
  );
  return {
    mode: "generate",
    checkpoint: serializeCheckpoint(state, state.corpus.data || ""),
    summary: makeSummary(state, result),
    ...result,
    warnings: state.config.warnings,
  };
}

function handleInspect(request, config, mode) {
  const state = loadStateForInference(request, config, true);
  return {
    mode,
    checkpoint: serializeCheckpoint(state, state.corpus.data || ""),
    summary: makeSummary(state, {
      vocab_size: state.vocab_size,
      trained_steps: state.optimizer.step,
      last_loss: state.meta.last_loss,
      corpus_length: state.corpus.data.length,
      block_size: state.config.block_size,
      n_embd: state.config.n_embd,
      ff_hidden: state.config.ff_hidden,
    }),
    vocab_size: state.vocab_size,
    trained_steps: state.optimizer.step,
    last_loss: state.meta.last_loss,
    corpus_length: state.corpus.data.length,
    warnings: state.config.warnings,
  };
}

function handleSave(request, config) {
  const state = loadStateForInference(request, config, true);
  return {
    mode: "save",
    checkpoint: serializeCheckpoint(state, state.corpus.data || ""),
    summary: makeSummary(state, {
      message: "Checkpoint validated and ready to save.",
      trained_steps: state.optimizer.step,
      last_loss: state.meta.last_loss,
    }),
    trained_steps: state.optimizer.step,
    last_loss: state.meta.last_loss,
    warnings: state.config.warnings,
  };
}

function loadStateForInference(request, config, allowInspectOnly) {
  if (!request.checkpoint) {
    throw new Error("This mode requires a checkpoint.");
  }
  const checkpointState = deserializeCheckpoint(request.checkpoint);
  const state = hydrateState(checkpointState, config);
  if (!allowInspectOnly && state.optimizer.step < 1) {
    throw new Error("Checkpoint has no trained weights yet.");
  }
  return state;
}

function validateCorpus(data, config) {
  if (!data || data.length < 2) {
    throw new Error("data must contain at least 2 characters.");
  }
  if (data.length < config.block_size + 1) {
    throw new Error("data must contain at least block_size + 1 characters.");
  }
  if (data.length > 4000) {
    throw new Error("data is too large for v1. Keep it under 4000 characters.");
  }
}

function initializeStateFromData(data, config) {
  const vocab = Array.from(new Set(data.split("")));
  vocab.sort();
  if (vocab.length < 2) {
    throw new Error("Corpus must contain at least 2 unique characters.");
  }

  const char_to_id = {};
  const id_to_char = {};
  for (let i = 0; i < vocab.length; i += 1) {
    char_to_id[vocab[i]] = i;
    id_to_char[i] = vocab[i];
  }

  const seed = hashStringToSeed(data + "|" + JSON.stringify(config));
  const rng = createRng(seed);
  const scale = 0.02;

  const params = {
    token_embedding: randomMatrix(vocab.length, config.n_embd, scale, rng),
    position_embedding: randomMatrix(config.block_size, config.n_embd, scale, rng),
    ln1_gamma: filledVector(config.n_embd, 1.0),
    ln1_beta: filledVector(config.n_embd, 0.0),
    attn_wq: randomMatrix(config.n_embd, config.n_embd, scale, rng),
    attn_bq: filledVector(config.n_embd, 0.0),
    attn_wk: randomMatrix(config.n_embd, config.n_embd, scale, rng),
    attn_bk: filledVector(config.n_embd, 0.0),
    attn_wv: randomMatrix(config.n_embd, config.n_embd, scale, rng),
    attn_bv: filledVector(config.n_embd, 0.0),
    attn_wo: randomMatrix(config.n_embd, config.n_embd, scale, rng),
    attn_bo: filledVector(config.n_embd, 0.0),
    ln2_gamma: filledVector(config.n_embd, 1.0),
    ln2_beta: filledVector(config.n_embd, 0.0),
    ff_w1: randomMatrix(config.n_embd, config.ff_hidden, scale, rng),
    ff_b1: filledVector(config.ff_hidden, 0.0),
    ff_w2: randomMatrix(config.ff_hidden, config.n_embd, scale, rng),
    ff_b2: filledVector(config.n_embd, 0.0),
    lnf_gamma: filledVector(config.n_embd, 1.0),
    lnf_beta: filledVector(config.n_embd, 0.0),
    lm_head_w: randomMatrix(config.n_embd, vocab.length, scale, rng),
    lm_head_b: filledVector(vocab.length, 0.0),
  };

  return {
    version: 1,
    config: { ...config },
    vocab,
    vocab_size: vocab.length,
    char_to_id,
    id_to_char,
    params,
    optimizer: makeOptimizer(params),
    meta: {
      created_seed: seed,
      last_loss: null,
      last_training_example: "",
      last_target_example: "",
    },
    corpus: {
      data,
    },
  };
}

function hydrateState(checkpointState, overrideConfig) {
  const mergedConfig = sanitizeConfig({
    ...checkpointState.config,
    ...overrideConfig,
  });
  mergedConfig.block_size = checkpointState.config.block_size;
  mergedConfig.n_embd = checkpointState.config.n_embd;
  mergedConfig.ff_hidden = checkpointState.config.ff_hidden;
  mergedConfig.n_layer = 1;
  mergedConfig.n_head = 1;
  mergedConfig.batch_size = 1;

  return {
    version: checkpointState.version || 1,
    config: mergedConfig,
    vocab: checkpointState.vocab,
    vocab_size: checkpointState.vocab.length,
    char_to_id: checkpointState.char_to_id,
    id_to_char: checkpointState.id_to_char,
    params: checkpointState.params,
    optimizer: checkpointState.optimizer,
    meta: checkpointState.meta || {
      last_loss: null,
      last_training_example: "",
      last_target_example: "",
    },
    corpus: checkpointState.corpus || {
      data: "",
    },
  };
}

function serializeCheckpoint(state, data) {
  return JSON.stringify({
    version: 1,
    config: {
      block_size: state.config.block_size,
      n_layer: 1,
      n_head: 1,
      n_embd: state.config.n_embd,
      ff_hidden: state.config.ff_hidden,
      batch_size: 1,
      learning_rate: state.config.learning_rate,
      train_steps: state.config.train_steps,
      sample_length: state.config.sample_length,
      top_k: state.config.top_k,
      grad_clip: state.config.grad_clip,
      seed: state.config.seed,
      beta1: state.config.beta1,
      beta2: state.config.beta2,
      eps: state.config.eps,
      temperature: state.config.temperature,
    },
    vocab: state.vocab,
    char_to_id: state.char_to_id,
    id_to_char: state.id_to_char,
    params: state.params,
    optimizer: state.optimizer,
    meta: state.meta,
    corpus: {
      data: data || state.corpus.data || "",
      length: (data || state.corpus.data || "").length,
      vocab_size: state.vocab_size,
    },
  });
}

function deserializeCheckpoint(checkpointText) {
  let parsed;
  if (typeof checkpointText === "string") {
    parsed = JSON.parse(checkpointText);
  } else {
    parsed = checkpointText;
  }
  if (!parsed || !parsed.params || !parsed.vocab || !parsed.config) {
    throw new Error("Invalid checkpoint JSON.");
  }
  return parsed;
}

function encodeText(state, text) {
  const tokens = [];
  for (const ch of text) {
    if (!(ch in state.char_to_id)) {
      throw new Error("Prompt or corpus contains unseen character: " + ch);
    }
    tokens.push(state.char_to_id[ch]);
  }
  return tokens;
}

function decodeTokens(state, tokens) {
  let out = "";
  for (const token of tokens) {
    out += state.id_to_char[token];
  }
  return out;
}

function sampleTrainingWindow(tokens, state) {
  const maxStart = tokens.length - state.config.block_size - 1;
  const start = state.optimizer.step % (maxStart + 1);
  const x = tokens.slice(start, start + state.config.block_size);
  const y = tokens.slice(start + 1, start + 1 + state.config.block_size);
  return { x, y };
}

function trainStep(state, xTokens, yTokens) {
  const forward = forwardPass(state, xTokens, yTokens);
  const grads = backwardPass(state, forward, yTokens);
  const clipScale = clipGradients(grads, state.config.grad_clip);
  state.optimizer.step += 1;
  applyAdamAll(state, grads, state.optimizer.step);
  state.meta.last_grad_clip_scale = clipScale;
  return {
    loss: forward.loss,
  };
}

function forwardPass(state, tokenIds, targets) {
  const p = state.params;
  const T = tokenIds.length;
  const C = state.config.n_embd;

  const x0 = zeros2D(T, C);
  for (let t = 0; t < T; t += 1) {
    const token = tokenIds[t];
    for (let c = 0; c < C; c += 1) {
      x0[t][c] = p.token_embedding[token][c] + p.position_embedding[t][c];
    }
  }

  const ln1 = layerNormForward(x0, p.ln1_gamma, p.ln1_beta);
  const q = linearForward(ln1.y, p.attn_wq, p.attn_bq);
  const k = linearForward(ln1.y, p.attn_wk, p.attn_bk);
  const v = linearForward(ln1.y, p.attn_wv, p.attn_bv);
  const attn = attentionForward(q.y, k.y, v.y);
  const attnProj = linearForward(attn.out, p.attn_wo, p.attn_bo);

  const x1 = addMatrices(x0, attnProj.y);
  const ln2 = layerNormForward(x1, p.ln2_gamma, p.ln2_beta);
  const ff1 = linearForward(ln2.y, p.ff_w1, p.ff_b1);
  const gelu = geluForward(ff1.y);
  const ff2 = linearForward(gelu.y, p.ff_w2, p.ff_b2);
  const x2 = addMatrices(x1, ff2.y);
  const lnf = layerNormForward(x2, p.lnf_gamma, p.lnf_beta);
  const logits = linearForward(lnf.y, p.lm_head_w, p.lm_head_b);
  const lossResult = targets ? crossEntropyLoss(logits.y, targets) : null;

  return {
    tokenIds,
    targets,
    x0,
    ln1,
    q,
    k,
    v,
    attn,
    attnProj,
    x1,
    ln2,
    ff1,
    gelu,
    ff2,
    x2,
    lnf,
    logits,
    loss: lossResult ? lossResult.loss : null,
    dlogits: lossResult ? lossResult.dlogits : null,
  };
}

function backwardPass(state, forward, targets) {
  const p = state.params;
  const grads = makeGradientsLike(p);

  const lm = linearBackward(forward.dlogits, forward.logits.x, p.lm_head_w);
  grads.lm_head_w = lm.dW;
  grads.lm_head_b = lm.db;

  let dlnf = lm.dx;
  const lnfBack = layerNormBackward(dlnf, forward.lnf.x, p.lnf_gamma);
  grads.lnf_gamma = lnfBack.dGamma;
  grads.lnf_beta = lnfBack.dBeta;

  let dx2 = lnfBack.dx;
  let dff2 = copyMatrix(dx2);
  let dx1 = copyMatrix(dx2);

  const ff2Back = linearBackward(dff2, forward.ff2.x, p.ff_w2);
  grads.ff_w2 = ff2Back.dW;
  grads.ff_b2 = ff2Back.db;

  const geluBack = geluBackward(ff2Back.dx, forward.ff1.y);
  const ff1Back = linearBackward(geluBack, forward.ff1.x, p.ff_w1);
  grads.ff_w1 = ff1Back.dW;
  grads.ff_b1 = ff1Back.db;

  const ln2Back = layerNormBackward(ff1Back.dx, forward.ln2.x, p.ln2_gamma);
  grads.ln2_gamma = ln2Back.dGamma;
  grads.ln2_beta = ln2Back.dBeta;
  dx1 = addMatrices(dx1, ln2Back.dx);

  const dattnProj = copyMatrix(dx1);
  let dx0 = copyMatrix(dx1);

  const attnProjBack = linearBackward(dattnProj, forward.attnProj.x, p.attn_wo);
  grads.attn_wo = attnProjBack.dW;
  grads.attn_bo = attnProjBack.db;

  const attnBack = attentionBackward(attnProjBack.dx, forward.attn, forward.q.y, forward.k.y, forward.v.y);
  const qBack = linearBackward(attnBack.dq, forward.q.x, p.attn_wq);
  const kBack = linearBackward(attnBack.dk, forward.k.x, p.attn_wk);
  const vBack = linearBackward(attnBack.dv, forward.v.x, p.attn_wv);

  grads.attn_wq = qBack.dW;
  grads.attn_bq = qBack.db;
  grads.attn_wk = kBack.dW;
  grads.attn_bk = kBack.db;
  grads.attn_wv = vBack.dW;
  grads.attn_bv = vBack.db;

  const dln1 = addMatrices(addMatrices(qBack.dx, kBack.dx), vBack.dx);
  const ln1Back = layerNormBackward(dln1, forward.ln1.x, p.ln1_gamma);
  grads.ln1_gamma = ln1Back.dGamma;
  grads.ln1_beta = ln1Back.dBeta;
  dx0 = addMatrices(dx0, ln1Back.dx);

  for (let t = 0; t < forward.tokenIds.length; t += 1) {
    const token = forward.tokenIds[t];
    for (let c = 0; c < state.config.n_embd; c += 1) {
      grads.token_embedding[token][c] += dx0[t][c];
      grads.position_embedding[t][c] += dx0[t][c];
    }
  }

  return grads;
}

function inferNext(state, prompt, topK) {
  if (!prompt) {
    throw new Error("infer requires a non-empty prompt.");
  }
  const promptTokens = encodeText(state, prompt);
  const contextTokens = promptTokens.slice(-state.config.block_size);
  const forward = forwardPass(state, contextTokens, null);
  const lastLogits = forward.logits.y[forward.logits.y.length - 1];
  const probs = softmax(lastLogits);
  const ranked = rankProbabilities(probs, state, topK);
  const next = ranked[0];
  return {
    used_context: decodeTokens(state, contextTokens),
    next_char: next.char,
    next_token_id: next.token_id,
    top_k: ranked,
  };
}

function generateFromState(state, prompt, steps, topK, deterministic) {
  if (!prompt) {
    throw new Error("generate requires a non-empty prompt.");
  }
  let generated = prompt;
  for (let i = 0; i < steps; i += 1) {
    const promptTokens = encodeText(state, generated);
    const contextTokens = promptTokens.slice(-state.config.block_size);
    const forward = forwardPass(state, contextTokens, null);
    const lastLogits = forward.logits.y[forward.logits.y.length - 1];
    const probs = softmaxWithTemperature(lastLogits, state.config.temperature);
    const ranked = rankProbabilities(probs, state, topK);
    const next = deterministic ? ranked[0] : ranked[sampleFromDistribution(ranked.map((item) => item.probability))];
    generated += next.char;
  }

  const finalTokens = encodeText(state, generated);
  const usedContext = decodeTokens(state, finalTokens.slice(-state.config.block_size));
  return {
    used_context: usedContext,
    generated_text: generated,
  };
}

function makeSummary(state, extras) {
  return JSON.stringify(
    {
      model: "transformers.shortcut micro-gpt",
      vocab_size: state.vocab_size,
      block_size: state.config.block_size,
      n_embd: state.config.n_embd,
      ff_hidden: state.config.ff_hidden,
      trained_steps: state.optimizer.step,
      last_loss: state.meta.last_loss,
      warnings: state.config.warnings,
      ...extras,
    },
    null,
    2
  );
}

function linearForward(x, W, b) {
  const rows = x.length;
  const outCols = W[0].length;
  const inCols = W.length;
  const y = zeros2D(rows, outCols);
  for (let i = 0; i < rows; i += 1) {
    for (let j = 0; j < outCols; j += 1) {
      let sum = b[j];
      for (let k = 0; k < inCols; k += 1) {
        sum += x[i][k] * W[k][j];
      }
      y[i][j] = sum;
    }
  }
  return { x, y };
}

function linearBackward(dy, x, W) {
  const rows = x.length;
  const inCols = x[0].length;
  const outCols = dy[0].length;
  const dx = zeros2D(rows, inCols);
  const dW = zeros2D(inCols, outCols);
  const db = filledVector(outCols, 0.0);

  for (let i = 0; i < rows; i += 1) {
    for (let j = 0; j < outCols; j += 1) {
      db[j] += dy[i][j];
      for (let k = 0; k < inCols; k += 1) {
        dW[k][j] += x[i][k] * dy[i][j];
        dx[i][k] += dy[i][j] * W[k][j];
      }
    }
  }
  return { dx, dW, db };
}

function layerNormForward(x, gamma, beta) {
  const eps = 1e-5;
  const rows = x.length;
  const cols = x[0].length;
  const y = zeros2D(rows, cols);
  const mean = filledVector(rows, 0.0);
  const variance = filledVector(rows, 0.0);
  const xHat = zeros2D(rows, cols);

  for (let i = 0; i < rows; i += 1) {
    let sum = 0.0;
    for (let j = 0; j < cols; j += 1) {
      sum += x[i][j];
    }
    mean[i] = sum / cols;
    let varSum = 0.0;
    for (let j = 0; j < cols; j += 1) {
      const diff = x[i][j] - mean[i];
      varSum += diff * diff;
    }
    variance[i] = varSum / cols;
    const denom = Math.sqrt(variance[i] + eps);
    for (let j = 0; j < cols; j += 1) {
      xHat[i][j] = (x[i][j] - mean[i]) / denom;
      y[i][j] = xHat[i][j] * gamma[j] + beta[j];
    }
  }

  return { x, y, mean, variance, xHat };
}

function layerNormBackward(dy, x, gamma) {
  const eps = 1e-5;
  const rows = x.length;
  const cols = x[0].length;
  const dx = zeros2D(rows, cols);
  const dGamma = filledVector(cols, 0.0);
  const dBeta = filledVector(cols, 0.0);

  for (let j = 0; j < cols; j += 1) {
    for (let i = 0; i < rows; i += 1) {
      const mean = average(x[i]);
      const variance = varianceOfRow(x[i], mean);
      const xHat = (x[i][j] - mean) / Math.sqrt(variance + eps);
      dGamma[j] += dy[i][j] * xHat;
      dBeta[j] += dy[i][j];
    }
  }

  for (let i = 0; i < rows; i += 1) {
    const mean = average(x[i]);
    const variance = varianceOfRow(x[i], mean);
    const stdInv = 1.0 / Math.sqrt(variance + eps);
    const dxHat = filledVector(cols, 0.0);
    for (let j = 0; j < cols; j += 1) {
      dxHat[j] = dy[i][j] * gamma[j];
    }
    let sumDxHat = 0.0;
    let sumDxHatXHat = 0.0;
    for (let j = 0; j < cols; j += 1) {
      const xHat = (x[i][j] - mean) * stdInv;
      sumDxHat += dxHat[j];
      sumDxHatXHat += dxHat[j] * xHat;
    }
    for (let j = 0; j < cols; j += 1) {
      const xHat = (x[i][j] - mean) * stdInv;
      dx[i][j] = (1.0 / cols) * stdInv * (cols * dxHat[j] - sumDxHat - xHat * sumDxHatXHat);
    }
  }

  return { dx, dGamma, dBeta };
}

function attentionForward(q, k, v) {
  const T = q.length;
  const C = q[0].length;
  const scale = 1.0 / Math.sqrt(C);
  const scores = zeros2D(T, T);
  const probs = zeros2D(T, T);
  const out = zeros2D(T, C);

  for (let i = 0; i < T; i += 1) {
    for (let j = 0; j < T; j += 1) {
      if (j > i) {
        scores[i][j] = -1e9;
        continue;
      }
      let dot = 0.0;
      for (let c = 0; c < C; c += 1) {
        dot += q[i][c] * k[j][c];
      }
      scores[i][j] = dot * scale;
    }
    probs[i] = softmax(scores[i]);
    for (let j = 0; j < T; j += 1) {
      for (let c = 0; c < C; c += 1) {
        out[i][c] += probs[i][j] * v[j][c];
      }
    }
  }

  return { q, k, v, scores, probs, out };
}

function attentionBackward(dout, cache, q, k, v) {
  const T = q.length;
  const C = q[0].length;
  const scale = 1.0 / Math.sqrt(C);
  const dq = zeros2D(T, C);
  const dk = zeros2D(T, C);
  const dv = zeros2D(T, C);
  const dprobs = zeros2D(T, T);
  const dscores = zeros2D(T, T);

  for (let i = 0; i < T; i += 1) {
    for (let j = 0; j < T; j += 1) {
      for (let c = 0; c < C; c += 1) {
        dprobs[i][j] += dout[i][c] * v[j][c];
        dv[j][c] += cache.probs[i][j] * dout[i][c];
      }
    }
  }

  for (let i = 0; i < T; i += 1) {
    let rowDot = 0.0;
    for (let j = 0; j < T; j += 1) {
      rowDot += dprobs[i][j] * cache.probs[i][j];
    }
    for (let j = 0; j < T; j += 1) {
      dscores[i][j] = cache.probs[i][j] * (dprobs[i][j] - rowDot);
    }
  }

  for (let i = 0; i < T; i += 1) {
    for (let j = 0; j < T; j += 1) {
      if (j > i) {
        continue;
      }
      for (let c = 0; c < C; c += 1) {
        dq[i][c] += dscores[i][j] * k[j][c] * scale;
        dk[j][c] += dscores[i][j] * q[i][c] * scale;
      }
    }
  }

  return { dq, dk, dv };
}

function geluForward(x) {
  const y = zeros2D(x.length, x[0].length);
  for (let i = 0; i < x.length; i += 1) {
    for (let j = 0; j < x[0].length; j += 1) {
      y[i][j] = geluScalar(x[i][j]);
    }
  }
  return { x, y };
}

function geluBackward(dy, x) {
  const dx = zeros2D(x.length, x[0].length);
  for (let i = 0; i < x.length; i += 1) {
    for (let j = 0; j < x[0].length; j += 1) {
      dx[i][j] = dy[i][j] * geluDerivative(x[i][j]);
    }
  }
  return dx;
}

function crossEntropyLoss(logits, targets) {
  const T = logits.length;
  const V = logits[0].length;
  const dlogits = zeros2D(T, V);
  let loss = 0.0;
  for (let i = 0; i < T; i += 1) {
    const probs = softmax(logits[i]);
    loss += -Math.log(Math.max(probs[targets[i]], 1e-12));
    for (let j = 0; j < V; j += 1) {
      dlogits[i][j] = probs[j];
    }
    dlogits[i][targets[i]] -= 1.0;
  }
  loss /= T;
  for (let i = 0; i < T; i += 1) {
    for (let j = 0; j < V; j += 1) {
      dlogits[i][j] /= T;
    }
  }
  return { loss, dlogits };
}

function softmax(values) {
  const maxVal = Math.max.apply(null, values);
  const exps = [];
  let sum = 0.0;
  for (let i = 0; i < values.length; i += 1) {
    const exp = Math.exp(values[i] - maxVal);
    exps.push(exp);
    sum += exp;
  }
  return exps.map((value) => value / sum);
}

function softmaxWithTemperature(values, temperature) {
  const scaled = values.map((value) => value / Math.max(temperature, 1e-6));
  return softmax(scaled);
}

function rankProbabilities(probs, state, topK) {
  const indexed = probs.map((probability, tokenId) => ({
    char: state.id_to_char[tokenId],
    token_id: tokenId,
    probability,
  }));
  indexed.sort((a, b) => b.probability - a.probability);
  return indexed.slice(0, Math.min(topK, indexed.length));
}

function sampleFromDistribution(probabilities) {
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  const normalized = probabilities.map((value) => value / total);
  const rng = Math.random();
  let cumulative = 0.0;
  for (let i = 0; i < normalized.length; i += 1) {
    cumulative += normalized[i];
    if (rng <= cumulative) {
      return i;
    }
  }
  return normalized.length - 1;
}

function makeOptimizer(params) {
  return {
    step: 0,
    token_embedding: makeMomentSlot(params.token_embedding),
    position_embedding: makeMomentSlot(params.position_embedding),
    ln1_gamma: makeMomentSlot(params.ln1_gamma),
    ln1_beta: makeMomentSlot(params.ln1_beta),
    attn_wq: makeMomentSlot(params.attn_wq),
    attn_bq: makeMomentSlot(params.attn_bq),
    attn_wk: makeMomentSlot(params.attn_wk),
    attn_bk: makeMomentSlot(params.attn_bk),
    attn_wv: makeMomentSlot(params.attn_wv),
    attn_bv: makeMomentSlot(params.attn_bv),
    attn_wo: makeMomentSlot(params.attn_wo),
    attn_bo: makeMomentSlot(params.attn_bo),
    ln2_gamma: makeMomentSlot(params.ln2_gamma),
    ln2_beta: makeMomentSlot(params.ln2_beta),
    ff_w1: makeMomentSlot(params.ff_w1),
    ff_b1: makeMomentSlot(params.ff_b1),
    ff_w2: makeMomentSlot(params.ff_w2),
    ff_b2: makeMomentSlot(params.ff_b2),
    lnf_gamma: makeMomentSlot(params.lnf_gamma),
    lnf_beta: makeMomentSlot(params.lnf_beta),
    lm_head_w: makeMomentSlot(params.lm_head_w),
    lm_head_b: makeMomentSlot(params.lm_head_b),
  };
}

function makeMomentSlot(shapeLike) {
  return {
    m: zerosLike(shapeLike),
    v: zerosLike(shapeLike),
  };
}

function makeGradientsLike(params) {
  return {
    token_embedding: zerosLike(params.token_embedding),
    position_embedding: zerosLike(params.position_embedding),
    ln1_gamma: zerosLike(params.ln1_gamma),
    ln1_beta: zerosLike(params.ln1_beta),
    attn_wq: zerosLike(params.attn_wq),
    attn_bq: zerosLike(params.attn_bq),
    attn_wk: zerosLike(params.attn_wk),
    attn_bk: zerosLike(params.attn_bk),
    attn_wv: zerosLike(params.attn_wv),
    attn_bv: zerosLike(params.attn_bv),
    attn_wo: zerosLike(params.attn_wo),
    attn_bo: zerosLike(params.attn_bo),
    ln2_gamma: zerosLike(params.ln2_gamma),
    ln2_beta: zerosLike(params.ln2_beta),
    ff_w1: zerosLike(params.ff_w1),
    ff_b1: zerosLike(params.ff_b1),
    ff_w2: zerosLike(params.ff_w2),
    ff_b2: zerosLike(params.ff_b2),
    lnf_gamma: zerosLike(params.lnf_gamma),
    lnf_beta: zerosLike(params.lnf_beta),
    lm_head_w: zerosLike(params.lm_head_w),
    lm_head_b: zerosLike(params.lm_head_b),
  };
}

function clipGradients(grads, maxNorm) {
  const totalSq =
    sumSquares(grads.token_embedding) +
    sumSquares(grads.position_embedding) +
    sumSquares(grads.ln1_gamma) +
    sumSquares(grads.ln1_beta) +
    sumSquares(grads.attn_wq) +
    sumSquares(grads.attn_bq) +
    sumSquares(grads.attn_wk) +
    sumSquares(grads.attn_bk) +
    sumSquares(grads.attn_wv) +
    sumSquares(grads.attn_bv) +
    sumSquares(grads.attn_wo) +
    sumSquares(grads.attn_bo) +
    sumSquares(grads.ln2_gamma) +
    sumSquares(grads.ln2_beta) +
    sumSquares(grads.ff_w1) +
    sumSquares(grads.ff_b1) +
    sumSquares(grads.ff_w2) +
    sumSquares(grads.ff_b2) +
    sumSquares(grads.lnf_gamma) +
    sumSquares(grads.lnf_beta) +
    sumSquares(grads.lm_head_w) +
    sumSquares(grads.lm_head_b);

  const norm = Math.sqrt(totalSq);
  if (norm <= maxNorm) {
    return 1.0;
  }

  const scale = maxNorm / Math.max(norm, 1e-12);
  scaleNested(grads, scale);
  return scale;
}

function scaleNested(object, scale) {
  for (const key of Object.keys(object)) {
    object[key] = scaleArray(object[key], scale);
  }
}

function scaleArray(value, scale) {
  if (typeof value[0] === "number") {
    return value.map((item) => item * scale);
  }
  return value.map((item) => scaleArray(item, scale));
}

function applyAdamAll(state, grads, step) {
  const beta1 = state.config.beta1;
  const beta2 = state.config.beta2;
  const eps = state.config.eps;
  const lr = state.config.learning_rate;
  applyAdam(state.params.token_embedding, grads.token_embedding, state.optimizer.token_embedding, step, lr, beta1, beta2, eps);
  applyAdam(state.params.position_embedding, grads.position_embedding, state.optimizer.position_embedding, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ln1_gamma, grads.ln1_gamma, state.optimizer.ln1_gamma, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ln1_beta, grads.ln1_beta, state.optimizer.ln1_beta, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_wq, grads.attn_wq, state.optimizer.attn_wq, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_bq, grads.attn_bq, state.optimizer.attn_bq, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_wk, grads.attn_wk, state.optimizer.attn_wk, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_bk, grads.attn_bk, state.optimizer.attn_bk, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_wv, grads.attn_wv, state.optimizer.attn_wv, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_bv, grads.attn_bv, state.optimizer.attn_bv, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_wo, grads.attn_wo, state.optimizer.attn_wo, step, lr, beta1, beta2, eps);
  applyAdam(state.params.attn_bo, grads.attn_bo, state.optimizer.attn_bo, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ln2_gamma, grads.ln2_gamma, state.optimizer.ln2_gamma, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ln2_beta, grads.ln2_beta, state.optimizer.ln2_beta, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ff_w1, grads.ff_w1, state.optimizer.ff_w1, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ff_b1, grads.ff_b1, state.optimizer.ff_b1, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ff_w2, grads.ff_w2, state.optimizer.ff_w2, step, lr, beta1, beta2, eps);
  applyAdam(state.params.ff_b2, grads.ff_b2, state.optimizer.ff_b2, step, lr, beta1, beta2, eps);
  applyAdam(state.params.lnf_gamma, grads.lnf_gamma, state.optimizer.lnf_gamma, step, lr, beta1, beta2, eps);
  applyAdam(state.params.lnf_beta, grads.lnf_beta, state.optimizer.lnf_beta, step, lr, beta1, beta2, eps);
  applyAdam(state.params.lm_head_w, grads.lm_head_w, state.optimizer.lm_head_w, step, lr, beta1, beta2, eps);
  applyAdam(state.params.lm_head_b, grads.lm_head_b, state.optimizer.lm_head_b, step, lr, beta1, beta2, eps);
}

function applyAdam(param, grad, slot, step, lr, beta1, beta2, eps) {
  if (typeof param[0] === "number") {
    for (let i = 0; i < param.length; i += 1) {
      slot.m[i] = beta1 * slot.m[i] + (1.0 - beta1) * grad[i];
      slot.v[i] = beta2 * slot.v[i] + (1.0 - beta2) * grad[i] * grad[i];
      const mHat = slot.m[i] / (1.0 - Math.pow(beta1, step));
      const vHat = slot.v[i] / (1.0 - Math.pow(beta2, step));
      param[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
    return;
  }

  for (let i = 0; i < param.length; i += 1) {
    applyAdam(param[i], grad[i], { m: slot.m[i], v: slot.v[i] }, step, lr, beta1, beta2, eps);
  }
}

function hashStringToSeed(text) {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function createRng(seed) {
  let state = seed >>> 0;
  return function next() {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomMatrix(rows, cols, scale, rng) {
  const out = [];
  for (let i = 0; i < rows; i += 1) {
    const row = [];
    for (let j = 0; j < cols; j += 1) {
      row.push(randomNormal(rng) * scale);
    }
    out.push(row);
  }
  return out;
}

function randomNormal(rng) {
  let u = 0.0;
  let v = 0.0;
  while (u === 0.0) {
    u = rng();
  }
  while (v === 0.0) {
    v = rng();
  }
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function zeros2D(rows, cols) {
  const out = [];
  for (let i = 0; i < rows; i += 1) {
    out.push(filledVector(cols, 0.0));
  }
  return out;
}

function zerosLike(shapeLike) {
  if (typeof shapeLike[0] === "number") {
    return filledVector(shapeLike.length, 0.0);
  }
  return shapeLike.map((item) => zerosLike(item));
}

function filledVector(length, value) {
  const out = [];
  for (let i = 0; i < length; i += 1) {
    out.push(value);
  }
  return out;
}

function addMatrices(a, b) {
  const out = zeros2D(a.length, a[0].length);
  for (let i = 0; i < a.length; i += 1) {
    for (let j = 0; j < a[0].length; j += 1) {
      out[i][j] = a[i][j] + b[i][j];
    }
  }
  return out;
}

function average(row) {
  let sum = 0.0;
  for (let i = 0; i < row.length; i += 1) {
    sum += row[i];
  }
  return sum / row.length;
}

function varianceOfRow(row, mean) {
  let sum = 0.0;
  for (let i = 0; i < row.length; i += 1) {
    const diff = row[i] - mean;
    sum += diff * diff;
  }
  return sum / row.length;
}

function copyMatrix(matrix) {
  return matrix.map((row) => row.slice());
}

function geluScalar(x) {
  return 0.5 * x * (1.0 + Math.tanh(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * Math.pow(x, 3))));
}

function geluDerivative(x) {
  const alpha = Math.sqrt(2.0 / Math.PI);
  const beta = 0.044715;
  const inner = alpha * (x + beta * Math.pow(x, 3));
  const tanhInner = Math.tanh(inner);
  const sech2 = 1.0 - tanhInner * tanhInner;
  return 0.5 * (1.0 + tanhInner) + 0.5 * x * sech2 * alpha * (1.0 + 3.0 * beta * x * x);
}

function sumSquares(array) {
  if (typeof array[0] === "number") {
    let total = 0.0;
    for (let i = 0; i < array.length; i += 1) {
      total += array[i] * array[i];
    }
    return total;
  }
  let total = 0.0;
  for (let i = 0; i < array.length; i += 1) {
    total += sumSquares(array[i]);
  }
  return total;
}

function clamp(value, minValue, maxValue) {
  return Math.max(minValue, Math.min(maxValue, value));
}
