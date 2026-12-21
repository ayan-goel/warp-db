SELECT o.order_id, o.order_date, o.priority,
       SUM(l.price_cents::BIGINT * (100 - l.discount_pct)) AS revenue
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.customer_id
JOIN lineitems AS l ON l.order_id = o.order_id
WHERE c.segment = 1 AND o.order_date < 19950315 AND l.ship_date > 19950315
GROUP BY o.order_id, o.order_date, o.priority
ORDER BY revenue DESC, o.order_date ASC, o.order_id ASC
LIMIT 10;
