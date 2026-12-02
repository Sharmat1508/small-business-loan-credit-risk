-- Do smaller loans default more often? (loan size buckets)
WITH sized AS (
    SELECT *,
        CASE
            WHEN gross_approved <   50000 THEN '1. Under $50K'
            WHEN gross_approved <  150000 THEN '2. $50K-$150K'
            WHEN gross_approved <  350000 THEN '3. $150K-$350K'
            WHEN gross_approved < 1000000 THEN '4. $350K-$1M'
            ELSE '5. $1M+'
        END AS loan_size_bucket
    FROM loans
)
SELECT
    loan_size_bucket,
    count(*)                                                       AS loans,
    round(avg(defaulted) * 100, 2)                                 AS default_rate_pct,
    round(sum(chargeoff_amount) / sum(gross_approved) * 100, 2)    AS loss_rate_pct,
    round(avg(sba_guarantee_pct) * 100, 1)                         AS avg_sba_guarantee_pct
FROM sized
GROUP BY loan_size_bucket
ORDER BY loan_size_bucket;
