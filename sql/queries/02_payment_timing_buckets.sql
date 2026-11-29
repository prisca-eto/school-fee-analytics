-- Q2. Distribution of payment timing relative to the due date (an ageing-style
--     report).  CASE bucketing + percentage-of-total with a window function.
WITH bucketed AS (
    SELECT
        CASE
            WHEN is_fully_paid = 0       THEN '6. Not fully paid'
            WHEN days_past_due <= 0      THEN '1. On or before due date'
            WHEN days_past_due <= 14     THEN '2. 1-14 days after due (within grace)'
            WHEN days_past_due <= 30     THEN '3. 15-30 days late'
            WHEN days_past_due <= 60     THEN '4. 31-60 days late'
            ELSE                              '5. 61+ days late'
        END AS timing_bucket,
        amount_due
    FROM invoices
    WHERE label_reliable = 1
)
SELECT
    timing_bucket,
    COUNT(*)                                             AS invoices,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)   AS pct_of_invoices,
    ROUND(SUM(amount_due) / 1000000.0, 1)                      AS billed_million_ngn
FROM bucketed
GROUP BY timing_bucket
ORDER BY timing_bucket;
