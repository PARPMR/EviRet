
import math
from typing import Optional

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular'
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        # x: [B, L, C]
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class PositionalEmbedding(nn.Module):
    """
    Fixed sinusoidal absolute positional embedding.

    For RetNet, this is optional because XPos inside retention already provides
    relative position information.
    """

    def __init__(self, d_model, max_len=10000):
        super(PositionalEmbedding, self).__init__()

        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[-1]])

        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        # x: [B, L, C]
        return self.pe[:, :x.size(1)]


class FixedEmbedding(nn.Module):
    """
    Fixed sinusoidal embedding table for discrete calendar fields.
    """

    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.requires_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            w[:, 1::2] = torch.cos(position * div_term)
        else:
            w[:, 1::2] = torch.cos(position * div_term[:w[:, 1::2].shape[-1]])

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class CalendarTemporalEmbedding(nn.Module):
    """
    Traditional discrete calendar temporal embedding.

    Supported fields:
        second, minute, hour, day, weekday, month

    Default x_mark order:
        [second, minute, hour, day, weekday, month]

    For compatibility with Informer-style datasets, set:
        configs.temporal_mark_order = 'month_day_weekday_hour_minute'

    Then x_mark order is:
        [month, day, weekday, hour, minute]

    Field ranges:
        second:  0-59
        minute:  0-59
        hour:    0-23
        day:     1-31, but 0 is tolerated
        weekday: 0-6
        month:   1-12, but 0 is tolerated
    """

    FIELD_SIZES = {
        'second': 60,
        'minute': 60,
        'hour': 24,
        'day': 32,
        'weekday': 7,
        'month': 13,
    }

    DEFAULT_ORDER = ('second', 'minute', 'hour', 'day', 'weekday', 'month')
    INFORMER_ORDER = ('month', 'day', 'weekday', 'hour', 'minute')

    def __init__(self, d_model, embed_type='fixed', freq='h', mark_order=None):
        super(CalendarTemporalEmbedding, self).__init__()

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding

        self.second_embed = Embed(self.FIELD_SIZES['second'], d_model)
        self.minute_embed = Embed(self.FIELD_SIZES['minute'], d_model)
        self.hour_embed = Embed(self.FIELD_SIZES['hour'], d_model)
        self.day_embed = Embed(self.FIELD_SIZES['day'], d_model)
        self.weekday_embed = Embed(self.FIELD_SIZES['weekday'], d_model)
        self.month_embed = Embed(self.FIELD_SIZES['month'], d_model)

        if mark_order is None:
            if freq in ['s', 'sec', 'second']:
                self.mark_order = self.DEFAULT_ORDER
            elif freq in ['t', 'min', 'minute']:
                self.mark_order = ('minute', 'hour', 'day', 'weekday', 'month')
            elif freq in ['h', 'hour']:
                self.mark_order = ('hour', 'day', 'weekday', 'month')
            elif freq in ['d', 'day']:
                self.mark_order = ('day', 'weekday', 'month')
            elif freq in ['w', 'week']:
                self.mark_order = ('weekday', 'month')
            elif freq in ['m', 'mon', 'month']:
                self.mark_order = ('month',)
            else:
                self.mark_order = self.DEFAULT_ORDER
        elif mark_order == 'month_day_weekday_hour_minute':
            self.mark_order = self.INFORMER_ORDER
        elif isinstance(mark_order, str):
            self.mark_order = tuple(item.strip() for item in mark_order.split(',') if item.strip())
        else:
            self.mark_order = tuple(mark_order)

        for field in self.mark_order:
            if field not in self.FIELD_SIZES:
                raise ValueError(f'Unsupported calendar field: {field}')

    def _embed_field(self, field, values):
        values = values.long()
        if field == 'second':
            return self.second_embed(values.clamp(0, 59))
        if field == 'minute':
            return self.minute_embed(values.clamp(0, 59))
        if field == 'hour':
            return self.hour_embed(values.clamp(0, 23))
        if field == 'day':
            return self.day_embed(values.clamp(0, 31))
        if field == 'weekday':
            return self.weekday_embed(values.clamp(0, 6))
        if field == 'month':
            return self.month_embed(values.clamp(0, 12))
        raise ValueError(f'Unsupported calendar field: {field}')

    def forward(self, x_mark):
        """
        x_mark: [B, L, C], integer calendar fields.
        """
        if x_mark is None:
            raise ValueError('CalendarTemporalEmbedding requires x_mark, but got None.')
        if x_mark.ndim != 3:
            raise ValueError(f'x_mark must be [B, L, C], got {tuple(x_mark.shape)}.')

        if x_mark.shape[-1] < len(self.mark_order):
            raise ValueError(
                f'x_mark has {x_mark.shape[-1]} fields, but mark_order requires {len(self.mark_order)}: '
                f'{self.mark_order}'
            )

        x_mark = x_mark.long()
        emb = 0
        for idx, field in enumerate(self.mark_order):
            emb = emb + self._embed_field(field, x_mark[..., idx])
        return emb


class ContinuousTemporalEmbedding(nn.Module):
    """
    Continuous temporal feature embedding.

    This is not the traditional calendar embedding. It is intended for
    degradation/lifetime data where x_mark contains continuous variables such as:
        [time_pos, delta_t, cumulative_cycles, stress_time]
    """

    def __init__(self, d_model, input_dim: Optional[int] = None, dropout=0.1, use_mlp=True):
        super().__init__()

        first_layer = nn.LazyLinear(d_model) if input_dim is None else nn.Linear(input_dim, d_model)

        if use_mlp:
            self.proj = nn.Sequential(
                first_layer,
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model)
            )
        else:
            self.proj = first_layer

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_mark):
        if x_mark is None:
            raise ValueError('ContinuousTemporalEmbedding requires x_mark, but got None.')

        if x_mark.ndim == 2:
            x_mark = x_mark.unsqueeze(-1)
        if x_mark.ndim != 3:
            raise ValueError(f'x_mark must be [B, L, C] or [B, L], got {tuple(x_mark.shape)}.')

        return self.norm(self.proj(x_mark.float()))


class HybridTemporalEmbedding(nn.Module):
    """
    Hybrid temporal embedding:
        calendar temporal embedding + continuous temporal embedding

    x_mark format:
        calendar fields first, continuous fields second.

    Example:
        mark_order = ['month', 'day', 'weekday', 'hour']
        continuous_mark_in = 2
        x_mark = [month, day, weekday, hour, time_pos, delta_t]
    """

    def __init__(
        self,
        d_model,
        embed_type='fixed',
        freq='h',
        mark_order=None,
        continuous_mark_in=2,
        dropout=0.1,
        continuous_use_mlp=True,
    ):
        super().__init__()
        self.calendar_embedding = CalendarTemporalEmbedding(
            d_model=d_model,
            embed_type=embed_type,
            freq=freq,
            mark_order=mark_order,
        )
        self.continuous_embedding = ContinuousTemporalEmbedding(
            d_model=d_model,
            input_dim=continuous_mark_in,
            dropout=dropout,
            use_mlp=continuous_use_mlp,
        )
        self.num_calendar_fields = len(self.calendar_embedding.mark_order)

    def forward(self, x_mark):
        if x_mark.ndim != 3:
            raise ValueError(f'x_mark must be [B, L, C], got {tuple(x_mark.shape)}.')

        if x_mark.shape[-1] < self.num_calendar_fields:
            raise ValueError(
                f'x_mark has {x_mark.shape[-1]} fields, but hybrid embedding requires at least '
                f'{self.num_calendar_fields} calendar fields.'
            )

        calendar_mark = x_mark[..., :self.num_calendar_fields]
        continuous_mark = x_mark[..., self.num_calendar_fields:]

        out = self.calendar_embedding(calendar_mark)

        if continuous_mark.shape[-1] > 0:
            out = out + self.continuous_embedding(continuous_mark)

        return out


class LSTMEmbedding(nn.Module):
    def __init__(self, d_model, c_in, hidden_size=None):
        super().__init__()
        if hidden_size is None:
            hidden_size = d_model

        self.lstm = nn.LSTM(
            input_size=c_in,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=False
        )
        self.proj = nn.Linear(hidden_size, d_model)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.proj(lstm_out)


class LSTM_TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model, hidden_size=None, num_lstm_layers=2, dropout=0.1):
        super().__init__()
        if hidden_size is None:
            hidden_size = d_model

        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=hidden_size,
            kernel_size=3,
            padding=1,
            padding_mode='circular'
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

        self.norm = nn.LayerNorm(hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_lstm_layers > 1 else 0
        )
        self.proj = nn.Linear(hidden_size, d_model)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        conv_out = self.token_conv(x).transpose(1, 2)
        norm_out = self.norm(conv_out)
        lstm_out, _ = self.lstm(norm_out)
        return self.proj(lstm_out)


class DataEmbedding(nn.Module):
    """
    Data embedding for Transformer/RetNet style time-series models.

    Composition:
        value_embedding
        + optional temporal_embedding
        + optional absolute position_embedding

    Temporal embedding modes:
        calendar:
            traditional discrete embedding for second/minute/hour/day/weekday/month.
        continuous:
            MLP embedding for continuous time/cycle features, e.g. [time_pos, delta_t].
        hybrid:
            calendar + continuous.

    Recommended for power-device lifetime prediction:
        temporal_embedding_type = 'continuous'
        use_position_embedding = False
        x_mark = [time_pos, delta_t]
    """

    def __init__(self, configs, c_in, d_model, freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()
        self.configs = configs
        self.freq = freq

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(
            d_model=d_model,
            max_len=getattr(configs, 'max_position_len', 10000)
        )

        temporal_type = getattr(configs, 'temporal_embedding_type', 'continuous')
        embed_type = getattr(configs, 'embed_type', 'fixed')
        mark_order = getattr(configs, 'temporal_mark_order', None)

        if temporal_type == 'calendar':
            self.temporal_embedding = CalendarTemporalEmbedding(
                d_model=d_model,
                embed_type=embed_type,
                freq=freq,
                mark_order=mark_order,
            )
        elif temporal_type == 'continuous':
            self.temporal_embedding = ContinuousTemporalEmbedding(
                d_model=d_model,
                input_dim=getattr(configs, 'mark_in', None),
                dropout=dropout,
                use_mlp=getattr(configs, 'temporal_use_mlp', True),
            )
        elif temporal_type == 'hybrid':
            self.temporal_embedding = HybridTemporalEmbedding(
                d_model=d_model,
                embed_type=embed_type,
                freq=freq,
                mark_order=mark_order,
                continuous_mark_in=getattr(configs, 'continuous_mark_in', 2),
                dropout=dropout,
                continuous_use_mlp=getattr(configs, 'temporal_use_mlp', True),
            )
        else:
            raise ValueError(
                "configs.temporal_embedding_type must be one of "
                "['calendar', 'continuous', 'hybrid']."
            )

        self.lstm_embedding = LSTMEmbedding(d_model=d_model, c_in=c_in, hidden_size=None)
        self.lstm_token_embedding = LSTM_TokenEmbedding(
            c_in=c_in,
            d_model=d_model,
            hidden_size=None,
            num_lstm_layers=getattr(configs, 'lstm_layers', 2),
            dropout=getattr(configs, 'dropout', dropout)
        )

        self.use_temporal_embedding = getattr(configs, 'use_temporal_embedding', True)
        self.use_position_embedding = getattr(configs, 'use_position_embedding', True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        model_name = getattr(self.configs, 'model', '')

        if x_mark is None and model_name == 'CLA':
            out = self.lstm_token_embedding(x)
        else:
            out = self.value_embedding(x)

            if self.use_temporal_embedding and x_mark is not None:
                out = out + self.temporal_embedding(x_mark)

        if self.use_position_embedding:
            out = out + self.position_embedding(x)

        return self.dropout(out)


class xPos(nn.Module):
    """
    Backward-compatible placeholder.

    The RetNet-specific XPos implementation should remain in layers/XPos.py.
    """

    def __init__(self, d_model, max_len=10000):
        super(xPos, self).__init__()
        self.position_embedding = PositionalEmbedding(d_model=d_model, max_len=max_len)

    def forward(self, x):
        return self.position_embedding(x)


if __name__ == '__main__':
    class ContinuousConfigs:
        mark_in = 2
        dropout = 0.1
        lstm_layers = 2
        model = 'RetNet'
        temporal_embedding_type = 'continuous'  # 'continuous'
        use_temporal_embedding = True
        use_position_embedding = False

    B, L, C = 2, 16, 21
    D = 64

    x = torch.randn(B, L, C)
    delta_t = torch.rand(B, L, 1)
    time_pos = torch.cumsum(delta_t, dim=1)
    x_mark = torch.cat([time_pos, delta_t], dim=-1)

    emb = DataEmbedding(ContinuousConfigs(), c_in=C, d_model=D, dropout=0.1)
    y = emb(x, x_mark)
    print('continuous:', y.shape)

    class CalendarConfigs:
        dropout = 0.1
        lstm_layers = 2
        model = 'RetNet'
        temporal_embedding_type = 'hybrid'  # 'calendar', 'hybrid'
        temporal_mark_order = ['month', 'day', 'weekday', 'hour']
        use_temporal_embedding = True
        use_position_embedding = True
        embed_type = 'fixed'

    x_mark_calendar = torch.randint(0, 10, (B, L, 4))
    x_mark_calendar[..., 0] = torch.randint(1, 13, (B, L))  # month
    x_mark_calendar[..., 1] = torch.randint(1, 32, (B, L))  # day
    x_mark_calendar[..., 2] = torch.randint(0, 7, (B, L))   # weekday
    x_mark_calendar[..., 3] = torch.randint(0, 24, (B, L))  # hour

    emb_calendar = DataEmbedding(CalendarConfigs(), c_in=C, d_model=D, dropout=0.1)
    y_calendar = emb_calendar(x, x_mark_calendar)
    print('calendar:', y_calendar.shape)
