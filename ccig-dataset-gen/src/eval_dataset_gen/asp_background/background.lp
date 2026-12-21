% Rules shared by all domains. background_<domain>.lp adds which relations a domain has, and
% anything that holds only in that domain.
% NOTE: property value declarations and choice rules are generated from
% PROPERTIES in domain.py — do not hardcode them here.

% ── Region layout (2×2 grid) ──────────────────────────────────────────────
% r0=top-left  | r1=top-right
% r2=bot-left  | r3=bot-right
right_R(r1, r0). right_R(r3, r0).
right_R(r1, r2). right_R(r3, r2).

lower_R(r2, r0). lower_R(r3, r0).
lower_R(r2, r1). lower_R(r3, r1).

% ── Properties of every spatial relation ──────────────────────────────────
opposite(left, right). opposite(front, behind). opposite(above, below).
opposite(D2, D1) :- opposite(D1, D2).

% A left of B means B right of A
hasRelationship(Y, X, D2) :- hasRelationship(X, Y, D1), opposite(D1, D2).

% A left of B rules out B left of A
:- hasRelationship(X, Y, D), hasRelationship(Y, X, D), X != Y.

% A left of B and B left of C means A left of C
hasRelationship(X, Z, D) :- hasRelationship(X, Y, D), hasRelationship(Y, Z, D), X != Z.

% ── Relations ruled out by regions ────────────────────────────────────────
% An object in the right column (r1, r3) is never left of one in the left column (r0, r2)
:- hasRelationship(X, Y, left), hasProperty(X, region, R1), hasProperty(Y, region, R2), right_R(R1, R2).
% An object in the bottom row (r2, r3) is never above one in the top row (r0, r1)
:- hasRelationship(X, Y, above), hasProperty(X, region, R1), hasProperty(Y, region, R2), lower_R(R1, R2).
