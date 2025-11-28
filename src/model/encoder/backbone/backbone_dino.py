# from dataclasses import dataclass
# from typing import Literal

# import torch
# from einops import rearrange, repeat
# from jaxtyping import Float
# from torch import Tensor, nn

# from ....dataset.types import BatchedViews
# from .backbone import Backbone
# from .backbone_resnet import BackboneResnet, BackboneResnetCfg


# @dataclass
# class BackboneDinoCfg:
#     name: Literal["dino"]
#     model: Literal["dino_vits16", "dino_vits8", "dino_vitb16", "dino_vitb8"]
#     d_out: int


# class BackboneDino(Backbone[BackboneDinoCfg]):
#     def __init__(self, cfg: BackboneDinoCfg, d_in: int) -> None:
#         super().__init__(cfg)
#         assert d_in == 3
#         self.dino = torch.hub.load("facebookresearch/dino:main", cfg.model)
#         self.resnet_backbone = BackboneResnet(
#             BackboneResnetCfg("resnet", "dino_resnet50", 4, False, cfg.d_out),
#             d_in,
#         )
#         self.global_token_mlp = nn.Sequential(
#             nn.Linear(768, 768),
#             nn.ReLU(),
#             nn.Linear(768, cfg.d_out),
#         )
#         self.local_token_mlp = nn.Sequential(
#             nn.Linear(768, 768),
#             nn.ReLU(),
#             nn.Linear(768, cfg.d_out),
#         )

#     def forward(
#         self,
#         context: BatchedViews,
#     ) -> Float[Tensor, "batch view d_out height width"]:
#         # Compute features from the DINO-pretrained resnet50.
#         resnet_features = self.resnet_backbone(context)

#         # Compute features from the DINO-pretrained ViT.
#         b, v, _, h, w = context["image"].shape
#         assert h % self.patch_size == 0 and w % self.patch_size == 0
#         tokens = rearrange(context["image"], "b v c h w -> (b v) c h w")
#         tokens = self.dino.get_intermediate_layers(tokens)[0]
#         global_token = self.global_token_mlp(tokens[:, 0])
#         local_tokens = self.local_token_mlp(tokens[:, 1:])

#         # Repeat the global token to match the image shape.
#         global_token = repeat(global_token, "(b v) c -> b v c h w", b=b, v=v, h=h, w=w)

#         # Repeat the local tokens to match the image shape.
#         local_tokens = repeat(
#             local_tokens,
#             "(b v) (h w) c -> b v c (h hps) (w wps)",
#             b=b,
#             v=v,
#             h=h // self.patch_size,
#             hps=self.patch_size,
#             w=w // self.patch_size,
#             wps=self.patch_size,
#         )

#         return resnet_features + local_tokens + global_token

#     @property
#     def patch_size(self) -> int:
#         return int("".join(filter(str.isdigit, self.cfg.model)))

#     @property
#     def d_out(self) -> int:
#         return self.cfg.d_out
from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor, nn

from ....dataset.types import BatchedViews
from .backbone import Backbone
from .backbone_resnet import BackboneResnet, BackboneResnetCfg


@dataclass
class BackboneDinoCfg:
    name: Literal["dino"]
    model: Literal["dino_vits16", "dino_vits8", "dino_vitb16", "dino_vitb8"]
    d_out: int


class BackboneDino(Backbone[BackboneDinoCfg]):
    def __init__(self, cfg: BackboneDinoCfg, d_in: int) -> None:
        super().__init__(cfg)
        assert d_in == 3

        # DINO ViT backbone
        self.dino = torch.hub.load("facebookresearch/dino:main", cfg.model)

        # DINO ResNet backbone (unchanged)
        self.resnet_backbone = BackboneResnet(
            BackboneResnetCfg("resnet", "dino_resnet50", 4, False, cfg.d_out),
            d_in,
        )

        # Projectors for global + local ViT tokens
        self.global_token_mlp = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, cfg.d_out),
        )
        self.local_token_mlp = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, cfg.d_out),
        )

    def forward(
        self,
        context: BatchedViews,
    ) -> Float[Tensor, str:'batch_view d_out height width']:
        """
        Standard BackboneDino forward: returns only the fused image features
        (same shape and semantics as the original implementation).
        """
        image_features, _ = self.forward_with_features(context)
        return image_features

    def forward_with_features(
        self,
        context: BatchedViews,
    ) -> Tuple[
        Float[Tensor, str:"batch view d_out height width"],  # image_features
        Tensor,                                          # vit_tokens (B*V, 1+HW/P², 768)
    ]:
        """
        Return both:
          - the fused image feature map (as before), and
          - the raw ViT tokens from the DINO backbone.
        """

        # 1) DINO ResNet features (unchanged)
        resnet_features = self.resnet_backbone(context)
        # resnet_features: (B, V, d_out, H, W)

        # 2) DINO ViT tokens
        b, v, _, h, w = context["image"].shape
        assert h % self.patch_size == 0 and w % self.patch_size == 0

        tokens_in = rearrange(context["image"], "b v c h w -> (b v) c h w")
        # vit_tokens: (B*V, 1 + HW/P², 768)
        vit_tokens = self.dino.get_intermediate_layers(tokens_in)[0]

        # 3) Project global and local tokens (same as original forward)
        # global_token: (B*V, d_out)
        global_token = self.global_token_mlp(vit_tokens[:, 0])
        # local_tokens: (B*V, HW/P², d_out)
        local_tokens = self.local_token_mlp(vit_tokens[:, 1:])

        # 4) Repeat the global token to match the image shape.
        # global_token: (B, V, d_out, H, W)
        global_token = repeat(global_token, "(b v) c -> b v c h w", b=b, v=v, h=h, w=w)

        # 5) Repeat the local tokens to match the image shape.
        # local_tokens: (B, V, d_out, H, W)
        local_tokens = repeat(
            local_tokens,
            "(b v) (hh ww) c -> b v c (hh hps) (ww wps)",
            b=b,
            v=v,
            hh=h // self.patch_size,
            hps=self.patch_size,
            ww=w // self.patch_size,
            wps=self.patch_size,
        )

        # 6) Final image feature map, same as before
        image_features = resnet_features + local_tokens + global_token
        # image_features: (B, V, d_out, H, W)

        return image_features, vit_tokens

    @property
    def patch_size(self) -> int:
        return int("".join(filter(str.isdigit, self.cfg.model)))

    @property
    def d_out(self) -> int:
        return self.cfg.d_out
