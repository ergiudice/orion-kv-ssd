# Prima integrazione su Apple Silicon

Ispezione mirata dei sorgenti, 16 dicembre 2026. Non sono stati eseguiti i benchmark degli altri progetti. I riferimenti indicano il perimetro letto, senza escludere funzionalità in altri percorsi o fork.

| Progetto e revisione | Licenza osservata | Evidenza e decisione |
|---|---|---|
| [MLX-LM v0.32.2](https://github.com/ml-explore/mlx-lm/tree/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/models) | MIT | Confrontati llama.py, cache.py e base.py con il pacchetto installato. Attention applica RoPE, update_and_fetch e SDPA. Riutilizzare proiezioni, RoPE, normalizzazione, MLP e testa. Sostituire il passaggio K/V → SDPA in un percorso separato. KVCache e QuantizedKVCache restano i controlli residenti. |
| [mlx-metal-kernels](https://github.com/manishklach/mlx-metal-kernels/blob/9fc1d38a0076a017ac8521653d3ab469abcc22bf/ops/kv_offload_ops.py) | Apache-2.0 | offload_kv_block estrae e può azzerare una porzione del tensore. prefetch_kv_block la reinserisce. Utile per studiare lo scheduling. Il percorso osservato conserva la forma della cache, quindi da solo non dimostra memoria limitata. |
| [oMLX](https://github.com/jundot/omlx/blob/cfb5c5360478c38acea937ab70a4615d2a38f126/omlx/cache/paged_ssd_cache.py) | Apache-2.0 | save_block e ripristino di prefissi sono utili per un server. Il test richiede invece letture durante il decode di una singola richiesta, verificabili separatamente. |
| [Quest](https://github.com/mit-han-lab/Quest/blob/01c1623bf9395009520874e989e29f683203b357/quest/models/QuestAttention.py) | MIT | Percorso PyTorch/CUDA con stima e selezione. Rinviato fino alla validazione della modalità esatta. |
| [Unsloth](https://github.com/unslothai/unsloth/blob/130a634bdb7749d1cdea65cb54e3d26ef2f5310e/studio/backend/core/inference/mlx_inference.py) | Apache-2.0 alla radice, AGPL-3.0 in Studio | Backend con generate_step, make_prompt_cache e kv_bits. Una futura integrazione dovrà instradare il forward completo, ad esempio tramite servizio indipendente. Nessun codice Studio incorporato. |

## Criteri fissati prima della prova

- Batch 1, modello Llama dense full attention, logits dell'ultimo token. Test sintetici GQA contro attenzione densa NumPy FP64 con atol e rtol 0,002 per output FP16. Rifiutare valori non finiti.
- Per SmolLM2 135M con pesi convertiti in FP16, misurare su identico prefisso il massimo errore assoluto dei logits, soglia esplorativa 0,25 e accordo greedy 100%. Segnalare le divergenze. Confrontare anche le cache native a 8 e 4 bit, senza applicare loro la soglia exact.
- Dimostrare letture in prefill e in decode, byte verificabili, storico più grande del budget KV imposto e assenza di crescita del pool. Resta separata la prova con un modello da 8B oltre la memoria fisicamente disponibile.
- Il costo delle pagine su file e il picco di processo vanno misurati separatamente. Un suggerimento F_NOCACHE non certifica il traffico fisico del dispositivo.
