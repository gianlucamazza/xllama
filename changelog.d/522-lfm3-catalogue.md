- **LFM3-1.7B joins the catalogue as `lfm3-1.7b`, the reasoning tier.** On
  Series S, with thinking on and the #981 reasoning budgets, it answered 44/50
  GSM8K items against 42/50 for `qwen3-1.7b`, with a median time-to-answer
  29 % lower and a peak of 1221 MiB, which passes the owner's #981 rule. It
  reasons by default (its template's default) and a request can turn that off.
  It hits the 1024-token cap more often (6/50 against 2/50); the catalogue
  `n_predict` is 1280, sized from that run but outside the measured setup.
  The LFM Open License v1.0 downloads with the weights. Refs #522, #981.
