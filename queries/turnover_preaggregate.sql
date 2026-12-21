WITH totals AS (
    SELECT symbol_id, SUM(price_ticks * qty)::BIGINT AS turnover, COUNT(*) AS matches
    FROM trades WHERE ts >= 100 AND ts < 110
    GROUP BY symbol_id
)
SELECT portfolio_id, SUM(turnover) AS turnover, SUM(matches) AS matches
FROM totals JOIN labels USING (symbol_id)
GROUP BY portfolio_id
ORDER BY turnover DESC, portfolio_id ASC
LIMIT 10;
