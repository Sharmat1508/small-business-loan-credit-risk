-- Which industries carry the most credit risk?
SELECT
    sector,
    count(*)                                                       AS loans,
    round(avg(defaulted) * 100, 2)                                 AS default_rate_pct,
    round(sum(chargeoff_amount) / sum(gross_approved) * 100, 2)    AS loss_rate_pct,
    round(avg(gross_approved), 0)                                  AS avg_loan_usd
FROM loans
WHERE sector <> 'Unknown'
GROUP BY sector
HAVING count(*) >= 500
ORDER BY default_rate_pct DESC;
