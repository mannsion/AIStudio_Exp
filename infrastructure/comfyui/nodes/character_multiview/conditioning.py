import torch


def _chunks(tokenizer, text):
    tokens = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False,
                       return_attention_mask=False)["input_ids"]
    capacity = int(tokenizer.model_max_length) - 2
    if capacity < 1 or capacity > 510:
        raise ValueError("The SDXL tokenizer has an unsupported context length.")
    chunks = [tokens[index:index + capacity] for index in range(0, len(tokens), capacity)]
    return chunks or [[]]


def encode_multiview_prompts(pipeline, positive, negative, device):
    """Keep every token using SDXL's penultimate layers and projected pooled output.

    Empty chunks equalize sequence lengths across both tokenizers and prompts.
    Pooled conditioning uses the final nonpadding chunk of encoder 2 for each
    prompt, while cross-attention sees every chunk. CLIP weighting syntax is not
    interpreted here; text is tokenized literally, as in the Diffusers pipeline.
    """
    tokenizers = (pipeline.tokenizer, pipeline.tokenizer_2)
    encoders = (pipeline.text_encoder, pipeline.text_encoder_2)
    if any(value is None for value in (*tokenizers, *encoders)):
        raise ValueError("Character multi-view requires both SDXL text tokenizers and encoders.")
    chunks = [[_chunks(tokenizer, text) for text in (positive, negative)]
              for tokenizer in tokenizers]
    chunk_count = max(len(prompt_chunks) for encoder_chunks in chunks for prompt_chunks in encoder_chunks)
    embeddings = [[], []]
    pooled = [None, None]
    for encoder_index, (tokenizer, encoder) in enumerate(zip(tokenizers, encoders)):
        context_length = int(tokenizer.model_max_length)
        if context_length != int(tokenizers[0].model_max_length):
            raise ValueError("The two SDXL tokenizers must have matching context lengths.")
        for prompt_index, prompt_chunks in enumerate(chunks[encoder_index]):
            padded = prompt_chunks + [[] for _ in range(chunk_count - len(prompt_chunks))]
            token_ids = []
            for chunk in padded:
                ids = [tokenizer.bos_token_id, *chunk, tokenizer.eos_token_id]
                token_ids.append(ids + [tokenizer.pad_token_id] * (context_length - len(ids)))
            output = encoder(torch.tensor(token_ids, dtype=torch.long, device=device),
                             output_hidden_states=True)
            hidden = output.hidden_states[-2]
            embeddings[prompt_index].append(hidden.reshape(1, chunk_count * context_length, -1))
            if encoder_index == 1:
                projected = output.text_embeds
                # Ignore empty chunks appended solely to align the sequences.
                final_chunk = len(prompt_chunks) - 1
                pooled[prompt_index] = projected[final_chunk:final_chunk + 1]
    return {
        "prompt_embeds": torch.cat(embeddings[0], dim=-1),
        "negative_prompt_embeds": torch.cat(embeddings[1], dim=-1),
        "pooled_prompt_embeds": pooled[0],
        "negative_pooled_prompt_embeds": pooled[1],
    }
