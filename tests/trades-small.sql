CREATE TABLE trades (
    trade_id BIGINT NOT NULL,
    symbol_id INTEGER NOT NULL,
    ts BIGINT NOT NULL,
    price_ticks BIGINT NOT NULL,
    qty INTEGER NOT NULL
);

CREATE TABLE labels (
    symbol_id INTEGER NOT NULL,
    portfolio_id INTEGER NOT NULL
);

INSERT INTO trades VALUES
    (1, 10, 100, 120, 2),
    (2, 10, 101, 100, 3),
    (3, 20, 102,  50, 4),
    (4, 30, 103, 999, 1),
    (5, 20,  99,  80, 2),
    (6, 20, 110,  70, 1);

INSERT INTO labels VALUES
    (10, 7), (10, 9), (20, 7), (20, 7), (40, 8);
