SELECT COALESCE(SUM(price_cents::BIGINT * discount_pct), 0) AS revenue
FROM lineitems
WHERE ship_date >= 19940101 AND ship_date < 19950101
  AND discount_pct BETWEEN 5 AND 7 AND quantity < 24;
