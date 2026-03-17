from dataclasses import dataclass, field


@dataclass
class JokerConfig:
    history_size: int = 20
    main_total_balls: int = 5
    main_max_number: int = 45
    joker_max_number: int = 20
    data_folder: str = "data/Joker"

    monte_carlo_sims: int = 30000
    lstm_epochs: int = 30
    lstm_batch_size: int = 32
    transformer_epochs: int = 30
    transformer_heads: int = 4
    ensemble_estimators: int = 100
    arima_window: int = 40
    validation_draws: int = 10

    top_n_display: int = 15
    ticket_core_pool: int = 8
    ticket_wild_pool_start: int = 8
    ticket_wild_pool_end: int = 18
    ticket_core_picks: int = 4
    ticket_wild_picks: int = 1

    model_weights: dict = field(default_factory=lambda: {
        'arima': 0.10,
        'lstm': 0.25,
        'transformer': 0.20,
        'monte_carlo': 0.10,
        'ensemble': 0.20,
        'financial': 0.15,
    })
