from uniir_for_pyserini.models.uniir_blip.backbone.med import BertConfig, BertModel

import torch
from torch import nn

from uniir_for_pyserini.models.uniir_blip.backbone.blip import create_vit, init_tokenizer
from uniir_for_pyserini.models.uniir_blip.backbone.transform.blip_transform import get_blip_transform


class BLIPFeatureFusion(nn.Module):
    def __init__(
        self,
        med_config="backbone/configs/med_config.json",
        image_size=224,
        vit="base",
        vit_grad_ckpt=False,
        vit_ckpt_layer=0,
        embed_dim=768,
        queue_size=57600,
        config=None,  # model config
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
        self.text_encoder = BertModel(config=med_config, add_pooling_layer=True)

        # The momentum encoders and queues below are only used in training, but the released
        # checkpoints contain them, so they are needed to load the weights.
        self.visual_encoder_m, vision_width = create_vit(vit, image_size)
        self.text_encoder_m = BertModel(config=med_config, add_pooling_layer=True)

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
        # We create zero mask for padding image.
        image_embeds = self.visual_encoder(image_batched)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image_batched.device)
        fused_emb = self.text_encoder(
            txt_dict_batched.input_ids,
            attention_mask=txt_dict_batched.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )  # shape: [batch_size*2 + hard_neg_num*batch_size, embed_dim]
        return fused_emb.pooler_output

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
