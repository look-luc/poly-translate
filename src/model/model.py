import torch
import torch.nn as nn
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from transformers import pipeline


class Conv1dStrided(nn.Module):

  def __init__(
      self,
      in_dim: int,
      out_dim: int,
      kernel_size: int = 5,
      stride: int = 4,
      causal: bool = False,
      channel_last: bool = True,
  ):
    super().__init__()
    self.causal = causal
    self.channel_last = channel_last
    self.kernel_size = kernel_size
    self.stride = stride

    # Symmetric padding for non-causal; manual left-padding for causal
    padding = 0 if causal else (kernel_size - 1) // 2

    self.conv = nn.Conv1d(
        in_channels=in_dim,
        out_channels=out_dim,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Convert (B, T, D) -> (B, D, T) for nn.Conv1d
    if self.channel_last:
      x = x.transpose(1, 2)

    # Apply left-only padding for streaming/causal audio models
    if self.causal:
      pad_left = self.kernel_size - 1
      x = nn.functional.pad(x, (pad_left, 0))

    x = self.conv(x)

    # Convert back to (B, T_out, D)
    if self.channel_last:
      x = x.transpose(1, 2)

    return x

class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, in_dim)
        # output shape: (batch_size, seq_len, out_dim)
        return self.net(x)

def load_loistic_pose_extractor(
    backend="mediapipe_holistic",
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    smooth_landmarks=True
):
    extractor = {}
    extractor["backend"] = backend
    extractor["static image mode"] = static_image_mode

    extractor["num body pts"] = 33
    extractor["num hand pts"] = 21
    EXTRACTOR.NUM_FACE_PTS = 468
    EXTRACTOR.COORDS_PER_PT = 3

class System:
    def __init__(self, config) -> None:
        self.system = {}

        self.system["audio backbone"] = ASRInferencePipeline(
            model_card="omniASR_LLM_7B",
            dtype='bfloat16',
            frozen=True
        )

        HIDDEN_DIM = 512

        layer = Conv1dStrided(
            in_dim=HIDDEN_DIM,
            out_dim=HIDDEN_DIM,
            kernel_size=5,
            stride=4,
            causal=False,  # Set True for real-time/streaming audio
            channel_last=True,  # Set False if input is already (Batch, Dim, Time)
        )

        # Dummy input: (Batch=2, Time=100 frames, Hidden_Dim=512)
        audio_features = torch.randn(2, 100, HIDDEN_DIM)

        self.system["audio downsampler"] = layer(audio_features)

        self.system["audio projector"] =MLPProjector(
            in_dim=HIDDEN_DIM,
            hidden_dim=2048,
            out_dim=config.llm_hidden_dim,
        )

        self.system["dino V2 backbone"] = pipeline(
            "image-feature-extraction",
            model="facebook/dinov2-large"
        )
