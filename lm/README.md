# lm/

Ham-radio language modeling, QSO responders, and ADIF logging:

- **`ngram_lm.py`**: Smoothed character n-gram LM (`CharNgramLM`) trained on
  the synthetic QSO corpus and ARRL W1AW transcripts for CTC beam search
  rescoring (`--lm ham_char_lm.json`).
- **`generate_qso_corpus.py`**: Generates synthetic contest/QSO CW traffic
  (Sweepstakes, Field Day, State QSO Parties, NAQP, DX contests, POTA).
- **`field_day_responder.py`**: Callsign/exchange extraction and stateless
  ARRL Field Day response generator.
- **`contact_responder.py`**: RST (including `5NN` cut numbers), name, QTH,
  and sign-off extraction plus response generators for general HF contacts and
  rag chewing.
- **`adif_log.py`**: ADIF 3.1.7 record formatting, log appending, UDP
  broadcasting, and duplicate-contact lookup.
