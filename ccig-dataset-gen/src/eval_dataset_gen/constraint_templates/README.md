Constraint templates
====================

Each file holds one constraint, written as rules for the clingo solver. There are 71 files.

The nine classes
----------------
Class  Files  Meaning                                       Example
C1     11     Some object has (or lacks) a property         A gray object is in the scene.
C2      9     Every object has (or lacks) a property        No object is rubber.
C3     10     Objects with one property also have another   Every green object is also metal.
C4      4     Some objects are linked by relations          A rubber object is behind a green object,
                                                            which is to the left of an object in r0.
C5      6     Every matching pair or triple meets a         If a metal object is behind a gray
              condition                                     object, then the latter is a cube.
C6      4     One object is related to all of a kind        Some green object is to the right of
                                                            every blue object.
C7      6     Every object of a kind has a related object   Every metal object has a gray object
                                                            behind it.
C8     18     A count is at least, at most or exactly N     There is at most one cylinder object.
C9      3     Two counts are equal                          There are as many cylinders as cyan
                                                            objects.

Placeholders
------------
Filled with random values when a prompt is generated:

P1', P2', ...   a property, such as color
V1', V2', ...   a value of that property, such as red
D1', D2', ...   a relation, such as left
N'              a number from 1 to 3

File names
----------
The name starts with the class, followed by the type of constraint. For example,
C8_1prop_atmost.txt is a C8 constraint on one property with an "at most" limit.

1prop, 2prop, ...     number of properties used
neg                   uses a negated property ("not red")
mix                   mixes normal and negated properties, or in C4 has one negated property
A / C                 the "if" part / the "then" part (C3 and C5)
atleast, atmost,      the kind of limit (C7 and C8)
exact
relational, propRel   also uses a relation

Facts used in the rules
-----------------------
object(X)                    X is an object
hasProperty(X, P, V)         property P of object X has value V
hasRelationship(X, Y, D)     X is in direction D of Y (X is left of Y)
