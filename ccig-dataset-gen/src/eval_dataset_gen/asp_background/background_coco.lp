% COCO's additions to background.lp: left, right, above, below.
%
% Relations are positions in the image, as in GenEval: they compare the centers of the two
% objects' boxes and hold only if the shift is clear. So a pair can have one relation (left),
% two (left and above), or none (centers too close). There is no depth: "above" means higher
% in the image, not on top of or physically higher.
%
% COCO has no regions, so the region rules in background.lp have no effect here.

{ hasRelationship(X, Y, left) } :- object(X), object(Y), X != Y.
{ hasRelationship(X, Y, above) } :- object(X), object(Y), X != Y.
