;; Intermediate Representation (IR) Specification
;; Constrained S-Expression Agent System

;; Top-level forms
(state ...)      ; System state representation
(act ...)        ; Actions (world and epistemic)
(event ...)      ; Observations and updates
(error ...)      ; Error conditions

;; Numeric cells with witnesses
(int n)                                    ; Simple integer
(real id μ σ2 :cred [l u] :wit w)         ; Normal-IG posterior (μ,σ²) + 95% CI
(ival lo hi :cred [l u] :wit w)           ; Interval with credible bounds
(rat p q :wit w)                          ; Rational p/q

;; Isomorphisms & orders (scaffold for V4+)
(iso id H α :map f :inv finv)             ; H = finite hypothesis set, α = Dirichlet params
(order id S cmp :beta [a b])              ; Beta posterior over constraint-satisfaction rate

;; Actions
(act (world <op> ... :cost [dt dflops d$]))          ; World action with cost vector
(act (clarify <query> :model m :cost [...]))         ; Clarification query
(act (ask-oracle φ :cap 200ms :cost [...]))         ; Oracle query with timeout
(act (repair term patch :lik L :cost [...]))        ; Repair action

;; Events
(event (observe id :lik <typed-likelihood> :wit w))  ; Observation with likelihood

;; Witness specification
;; wit = {id: sha256, src: {oracle|sim|ed}, parents: [sha256...]}
;; Stored externally in artifacts/witnesses/, IR carries only sha256

;; Cost vector components
;; dt:     milliseconds at 1× reference GPU
;; dflops: giga-FLOPs (counted)
;; d$:     estimated cloud $ at on-demand rates
;; risk:   side-penalty added by contracts (unsafe attempts)

;; Grammar constraints
;; - All s-expressions must be well-formed
;; - Type annotations must be consistent
;; - Witness references must be valid SHA256 hashes
;; - Cost vectors must have non-negative components