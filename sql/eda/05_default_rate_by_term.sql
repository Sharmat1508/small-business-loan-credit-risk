-- Loan term vs. risk (long terms usually mean real-estate collateral)
WITH termed AS (
    SELECT *,
        CASE
            WHEN term_months <=  12 THEN '1. Up to 1 yr'
            WHEN term_months <=  60 THEN '2. 1-5 yrs'
            WHEN term_months <= 120 THEN '3. 5-10 yrs'
            WHEN term_months <  240 THEN '4. 10-20 yrs'
            ELSE '5. 20+ yrs'
        END AS term_bucket
    FROM loans
)
SELECT
    term_bucket,
    count(*)                                   AS loans,
    round(avg(defaulted) * 100, 2)             AS default_rate_pct
FROM termed
GROUP BY term_bucket
ORDER BY term_bucket;
