SELECT l.portfolio_id,
       SUM(t.price_ticks * t.qty) AS turnover,
       COUNT(*) AS matches
FROM trades AS t
JOIN labels AS l ON t.symbol_id = l.symbol_id
WHERE t.ts >= 100 AND t.ts < 110
GROUP BY l.portfolio_id
ORDER BY turnover DESC, l.portfolio_id ASC
LIMIT 10;
