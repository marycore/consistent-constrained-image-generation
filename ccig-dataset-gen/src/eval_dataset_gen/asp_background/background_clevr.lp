% CLEVR's additions to background.lp: left, right, front, behind.
% All objects stand on the ground, so an object higher in the image is farther away.

% Every pair is ordered left/right and front/behind
hasRelationship(X, Y, left); hasRelationship(X, Y, right) :- object(X), object(Y), X != Y.
hasRelationship(X, Y, front); hasRelationship(X, Y, behind) :- object(X), object(Y), X != Y.

% An object in the bottom row (r2, r3) is never behind one in the top row (r0, r1).
% Since every pair is ordered, it is then in front; columns decide left/right the same way.
:- hasRelationship(X, Y, behind), hasProperty(X, region, R1), hasProperty(Y, region, R2), lower_R(R1, R2).
