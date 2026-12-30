from uniir_for_pyserini.models.uniir_blip.backbone.med import BertConfig, BertModel

import torch
from torch import nn

from uniir_for_pyserini.models.uniir_blip.backbone.blip import create_vit, init_tokenizer
from uniir_for_pyserini.models.uniir_blip.backbone.transform.blip_transform import get_blip_transform


class BLIPScoreFusion(nn.Module):
    def __init__(
        self,
        med_config="backbone/configs/med_config.json",
        image_size=224,
        vit="base",
        vit_grad_ckpt=False,
        vit_ckpt_layer=0,
        embed_dim=768,
        queue_size=57600,
        config=None,
    ):
        """
        Args:
            med_config (str): path for the mixture of encoder-decoder model's configuration file
            image_size (int): input image size
            vit (str): model size of vision transformer
        """
        super().__init__()

        self.visual_encoder, vision_width = create_vit(vit, image_size, vit_grad_ckpt, vit_ckpt_layer)
        self.image_size = image_size
        self.tokenizer = init_tokenizer()

        med_config = BertConfig.from_json_file(med_config)
        med_config.encoder_width = vision_width
        self.text_encoder = BertModel(config=med_config, add_pooling_layer=False)

        text_width = self.text_encoder.config.hidden_size
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)

        # The momentum encoders and queues below are only used in training, but the released
        # checkpoints contain them, so they are needed to load the weights.
        self.visual_encoder_m, vision_width = create_vit(vit, image_size)
        self.vision_proj_m = nn.Linear(vision_width, embed_dim)
        self.text_encoder_m = BertModel(config=med_config, add_pooling_layer=False)
        self.text_proj_m = nn.Linear(text_width, embed_dim)

        self.register_buffer("query_queue", torch.randn(embed_dim, queue_size))
        self.register_buffer("cand_queue", torch.randn(embed_dim, queue_size))
        self.register_buffer("idx_queue", torch.full((1, queue_size), -100))  # [1, queue_size]
        self.register_buffer("new_ptr_queue", torch.zeros(1, dtype=torch.long))

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        self.embed_dim = embed_dim
        self.config = config

    def get_img_preprocess_fn(self):
        is_train = self.training
        print(f"Using {'train' if is_train else 'val'} image transform")
        return get_blip_transform(self.image_size, min_scale=0.5, is_train=is_train)

    def get_tokenizer(self):
        def tokenizer_wrapper(txt):
            return self.tokenizer(
                txt,
                padding="max_length",
                truncation=True,
                max_length=self.config.tokenizer_max_length,
                return_tensors="pt",
            )

        return tokenizer_wrapper

    def encode_texts(self, texts: dict):
        """encode text into embeddings

        Args:
            texts (_type_): tokenized text with keys: input_ids, attention_mask

        Returns:
            text_embeddings (torch.Tensor()): text embeddings in shape [batch_size, embed_dim]
        """
        text_feat = self.text_encoder(
            texts.input_ids,
            attention_mask=texts.attention_mask,
            return_dict=True,
            mode="text",
        ).last_hidden_state[:, 0, :]
        text_embed = self.text_proj(text_feat)
        return text_embed

    def encode_images(self, images: torch.Tensor):
        """encode images into embeddings

        Args:
            images (torch.Tensor()): images in shape [batch_size, C, H, W]

        Returns:
            image_feat (torch.Tensor()): image embeddings in shape [batch_size, embed_dim]
            image_atts (torch.Tensor()): image attention masks in shape [batch_size, 1]
        """
        image_feat = self.visual_encoder(images)
        image_embed = image_feat[:, 0, :]
        image_embed = self.vision_proj(image_embed)
        return image_embed

    def fuse_embeddings(self, txt_emb: torch.Tensor, img_emb: torch.Tensor):
        """fuse image and text embeddings at score level

        Args:
            txt_emb (torch.Tensor): text embeddings in shape [batch_size, embed_dim]
            img_emb (torch.Tensor): image embeddings in shape [batch_size, embed_dim]

        Returns:
            fused_emb (torch.Tensor): fused embeddings in shape [batch_size, embed_dim]
        """
        fused_emb = img_emb + txt_emb
        return fused_emb

    def encode_multimodal_input(self, txt_dict_batched, image_batched, txt_mask, img_mask):
        """encode multimodal input into embeddings

        Args:
            txt_dict_batched
            image_batched (torch.Tensor): images in shape [batch_size, C, H, W]
            txt_mask (torch.Tensor): text attention masks in shape [batch_size, seq_len]
            img_mask (torch.Tensor): image attention masks in shape [batch_size, 1]

        Returns:
            fused_emb (torch.Tensor): fused embeddings in shape [batch_size, embed_dim]
        """
        txt_emb = self.encode_texts(txt_dict_batched) * txt_mask.unsqueeze(-1)
        img_emb = self.encode_images(image_batched) * img_mask.unsqueeze(-1)
        fused_emb = self.fuse_embeddings(txt_emb, img_emb)
        return fused_emb

    def forward(self, batch):
        return self.encode_mbeir_batch(batch)

    def encode_mbeir_batch(self, batch):
        # Get id_list
        id_list = batch.get("did_list") or batch.get("qid_list")
        if id_list is None:
            raise ValueError("id_list not found in batch.")

        # Compute embeddings
        embeddings = self.encode_multimodal_input(
            batch["txt_batched"],
            batch["image_batched"],
            batch["txt_mask_batched"],
            batch["image_mask_batched"],
        )
        assert embeddings.size(0) == len(id_list), "embeddings and id_batched must have the same batch size."
        return embeddings, id_list
