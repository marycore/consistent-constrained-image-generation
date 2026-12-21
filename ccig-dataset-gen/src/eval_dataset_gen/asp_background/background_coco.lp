% COCO's additions to background.lp: left, right, above, below.
%
% Relations are positions in the image, as in GenEval: they compare the centers of the two
% objects' boxes and hold only if the shift is clear. So a pair can have one relation (left),
% two (left and above), or none (centers too close). There is no depth: "above" means higher
% in the image, not on top of or physically higher.
%
% Regions only rule relations out (see background.lp); they never guarantee one, because the
% shift may be too small.

{ hasRelationship(X, Y, left) } :- object(X), object(Y), X != Y.
{ hasRelationship(X, Y, above) } :- object(X), object(Y), X != Y.
