"""
Score level fusion model using CLIP
Code adapted from OpenAI's CLIP codebase
"""

from torch import nn
import clip

from uniir_for_pyserini.models.uniir_clip.clip_builder import build_clip


class CLIPScoreFusion(nn.Module):
    def __init__(
        self,
        model_name="ViT-B/32",
        device="cuda",
    ):
        super().__init__()

        # Untrained weights: the caller must load a UniIR checkpoint
        self.clip_model, self.img_preprocess_fn = build_clip(model_name, device)
        self.tokenizer = clip.tokenize

    def get_img_preprocess_fn(self):
        return self.img_preprocess_fn

    def get_tokenizer(self):
        def tokenizer_wrapper(txt):
            tokenizer = self.tokenizer
            txt_tensor = tokenizer(txt, context_length=77, truncate=True)
            return txt_tensor

        return tokenizer_wrapper

    def encode_text(self, text_tensor):
        return self.clip_model.encode_text(text_tensor)

    def encode_image(self, image_tensor):
        return self.clip_model.encode_image(image_tensor)

    def fuse_embeddings(self, img_emb, txt_emb):
        fused_emb = img_emb + txt_emb
        return fused_emb

    def encode_multimodal_input(self, txt_tensor, img_tensor, txt_mask, img_mask):
        """
        :param txt_tensor:
        :param img_tensor:
        :param txt_mask:  expected shape: [batch_size, 1]
        :param img_mask:  expected shape: [batch_size, 1]
        :return:
        """
        txt_emb = self.encode_text(txt_tensor) * txt_mask.unsqueeze(-1)
        img_emb = self.encode_image(img_tensor) * img_mask.unsqueeze(-1)
        return self.fuse_embeddings(txt_emb, img_emb)  # shape: [batch_size, embed_dim]

    def forward(self, batch):
        return self.encode_mbeir_batch(batch)

    def encode_mbeir_batch(self, batch):
        # Get hashed id_list
        id_list = batch.get("did_list") or batch.get("qid_list")
        assert id_list is not None, "id_list must be provided."
        assert isinstance(id_list[0], int), "id_list must be hashed to int."

        # Compute embeddings
        embeddings = self.encode_multimodal_input(
            batch["txt_batched"],
            batch["image_batched"],
            batch["txt_mask_batched"],
            batch["image_mask_batched"],
        )
        assert embeddings.size(0) == len(id_list), "embeddings and id_batched must have the same batch size."
        return embeddings, id_list
