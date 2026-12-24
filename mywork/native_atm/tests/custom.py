"""Independent OpenMM expression for comparison only. Requires 3*rc < shortest box edge."""
import openmm as mm
import numpy as np
from phyneo_atm import GROUP, SCALE_NAME, read_c9


def add_custom(system, types, molecules, rc, rs, scale=1.0):
    expr = (f'{SCALE_NAME}*c9(t1,t2,t3)*(1+0.375*(x+y-z)*(x+z-y)*(y+z-x)/(x*y*z))'
            '/(a*b*c)^3')
    if rs < rc:
        expr += '*sa*sb*sc'
        for r in 'abc':
            expr += (f';s{r}=1-u{r}^3*(10-15*u{r}+6*u{r}^2)'
                     f';u{r}=max(0,({r}-{rs})/({rc}-{rs}))')
    expr += ';x=a*a;y=b*b;z=c*c;a=distance(p1,p2);b=distance(p1,p3);c=distance(p2,p3)'
    force = mm.CustomManyParticleForce(3, expr)
    force.setPermutationMode(force.SinglePermutation)
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setCutoffDistance(rc)
    force.addTabulatedFunction('c9', mm.Discrete3DFunction(4, 4, 4, read_c9().ravel(order='F')))
    force.addGlobalParameter(SCALE_NAME, scale)
    force.addPerParticleParameter('t')
    seen = {}
    for i, (t, m) in enumerate(zip(types, molecules)):
        force.addParticle([float(t)])
        for j in seen.setdefault(m, []):
            force.addExclusion(j, i)
        seen[m].append(i)
    force.setForceGroup(GROUP)
    return system.addForce(force)
