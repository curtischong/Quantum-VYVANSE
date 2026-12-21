#pragma once
// ============================================================================
// Quantum-VYVANSE Batched-B Hybrid Exact Exchange (EXX) + ACE CUDA Kernels
// Supports: HSE06 (exact pbexsr), PBE0, HF; collinear & noncollinear+SOC;
//           Norm-Conserving & Ultrasoft (USPP addusxx_g + newdxx_g + becp_rotate).
// Exact parity with Quantum ESPRESSO XClib/qe_funct_exch_gga.f90, exx_std.f90,
// exx_base.f90, and us_exx.f90.
// ============================================================================

namespace vyv_batch {

// ----------------------------------------------------------------------------
// 1. Exact QE Exponential Integral E_1(x) & HSE06 Short-Range PBE Exchange (pbexsr)
//    Ported line-by-line from XClib/qe_funct_exch_gga.f90
// ----------------------------------------------------------------------------
__device__ __forceinline__ double dev_expint1(double x) {
    constexpr double eps = 1.0e-12;
    constexpr double euler = 0.577215664901532860606512;
    if (x <= 0.0) return 0.0;
    if (x > 1.0) {
        double b = x + 1.0;
        double c = 1.0e290;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 200; ++i) {
            double a = -(double)i * (double)i;
            b += 2.0;
            d = 1.0 / (a * d + b);
            c = b + a / c;
            double del = c * d;
            h *= del;
            if (fabs(del - 1.0) <= eps) break;
        }
        return h * exp(-x);
    } else {
        double ans = -log(x) - euler;
        double fact = 1.0;
        for (int i = 1; i <= 200; ++i) {
            fact *= -x / (double)i;
            double del = -fact / (double)i;
            ans += del;
            if (fabs(del) < fabs(ans) * eps) break;
        }
        return ans;
    }
}

__device__ __forceinline__ void dev_wpbe_analy_erfc_approx_grad(
    double rho, double s, double omega,
    double& Fx_wpbe, double& d1rfx, double& d1sfx
) {
    constexpr double Zero = 0.0, One = 1.0, Two = 2.0, Three = 3.0, Four = 4.0;
    constexpr double Five = 5.0, Six = 6.0, Seven = 7.0, Eight = 8.0, Nine = 9.0, Ten = 10.0;
    constexpr double Fifteen = 15.0, Sixteen = 16.0;
    constexpr double r12 = 12.0, r20 = 20.0, r25 = 25.0, r27 = 27.0, r30 = 30.0;
    constexpr double r32 = 32.0, r36 = 36.0, r40 = 40.0, r54 = 54.0, r64 = 64.0;
    constexpr double r75 = 75.0, r81 = 81.0, r105 = 105.0, r128 = 128.0, r135 = 135.0;
    constexpr double r144 = 144.0, r243 = 243.0, r256 = 256.0, r288 = 288.0, r324 = 324.0;
    constexpr double r384 = 384.0, r729 = 729.0, r1215 = 1215.0, r2187 = 2187.0;
    constexpr double r6561 = 6561.0, r15309 = 15309.0;

    constexpr double f12 = 0.5, f13 = 1.0 / 3.0, f14 = 0.25;
    constexpr double f32 = 1.5, f34 = 0.75, f94 = 2.25, f98 = 1.125, f1516 = 15.0 / 16.0;
    constexpr double pi = 3.14159265358979323846;
    constexpr double pi2 = pi * pi;
    const double srpi = sqrt(pi);

    constexpr double ea1 = -1.128223946706117,  ea2 =  1.452736265762971;
    constexpr double ea3 = -1.243162299390327,  ea4 =  0.971824836115601;
    constexpr double ea5 = -0.568861079687373,  ea6 =  0.246880514820192;
    constexpr double ea7 = -0.065032363850763,  ea8 =  0.008401793031216;
    double eb1 = 1.455915450052607;

    constexpr double A = 1.0161144, B = -0.37170836, C = -0.077215461;
    constexpr double D = 0.57786348, E = -0.051955731, X = -8.0 / 9.0;

    constexpr double Ha1 = 9.79681e-3, Ha2 = 4.10834e-2, Ha3 = 1.87440e-1;
    constexpr double Ha4 = 1.20824e-3, Ha5 = 3.47188e-2;
    constexpr double Fc1 = 6.4753871,  Fc2 = 0.47965830;
    constexpr double EGa1 = -2.628417880e-2, EGa2 = -7.117647788e-2, EGa3 = 8.534541323e-2;
    constexpr double expei1 = 4.03640, expei2 = 1.15198, expei3 = 5.03627, expei4 = 4.19160;
    constexpr double EGscut = 8.0e-2, wcutoff = 14.0, expfcutoff = 700.0;

    double xkf = cbrt(Three * pi2 * rho);
    double A2 = A * A, A3 = A2 * A;
    double A12 = sqrt(A), A32 = A12 * A, A52 = A32 * A;

    double w = omega / xkf;
    double w2 = w * w, w3 = w2 * w, w4 = w2 * w2, w5 = w3 * w2, w6 = w5 * w, w7 = w6 * w, w8 = w7 * w;
    double d1rw = -(One / (Three * rho)) * w;

    double s2 = s * s, s3 = s2 * s, s4 = s2 * s2, s5 = s4 * s, s6 = s5 * s;

    double Hnum = Ha1 * s2 + Ha2 * s4;
    double Hden = One + Ha3 * s4 + Ha4 * s5 + Ha5 * s6;
    double H = Hnum / Hden;
    double d1sHnum = Two * Ha1 * s + Four * Ha2 * s3;
    double d1sHden = Four * Ha3 * s3 + Five * Ha4 * s4 + Six * Ha5 * s5;
    double d1sH = (Hden * d1sHnum - Hnum * d1sHden) / (Hden * Hden);

    double F = Fc1 * H + Fc2;
    double d1sF = Fc1 * d1sH;

    if (w > wcutoff) eb1 = 2.0;

    double Hsbw = s2 * H + eb1 * w2;
    double Hsbw2 = Hsbw * Hsbw, Hsbw3 = Hsbw2 * Hsbw;
    double Hsbw12 = sqrt(Hsbw), Hsbw32 = Hsbw12 * Hsbw, Hsbw52 = Hsbw32 * Hsbw, Hsbw72 = Hsbw52 * Hsbw;
    double d1sHsbw = d1sH * s2 + Two * s * H;
    double d1rHsbw = Two * eb1 * d1rw * w;

    double DHsbw = D + Hsbw;
    double DHsbw2 = DHsbw * DHsbw, DHsbw3 = DHsbw2 * DHsbw, DHsbw4 = DHsbw3 * DHsbw, DHsbw5 = DHsbw4 * DHsbw;
    double DHsbw12 = sqrt(DHsbw), DHsbw32 = DHsbw12 * DHsbw, DHsbw52 = DHsbw32 * DHsbw;
    double DHsbw72 = DHsbw52 * DHsbw, DHsbw92 = DHsbw72 * DHsbw;

    double HsbwA94 = f94 * Hsbw / A;
    double HsbwA942 = HsbwA94 * HsbwA94, HsbwA943 = HsbwA942 * HsbwA94, HsbwA945 = HsbwA943 * HsbwA942;
    double HsbwA9412 = sqrt(HsbwA94);

    double DHs = D + s2 * H;
    double DHs2 = DHs * DHs, DHs3 = DHs2 * DHs, DHs4 = DHs3 * DHs;
    double DHs72 = DHs3 * sqrt(DHs), DHs92 = DHs72 * DHs;
    double d1sDHs = Two * s * H + s2 * d1sH;

    double DHsw = DHs + w2;
    double DHsw2 = DHsw * DHsw, DHsw52 = sqrt(DHsw) * DHsw2, DHsw72 = DHsw52 * DHsw;
    double d1rDHsw = Two * d1rw * w;

    double EG, d1sEG;
    if (s > EGscut) {
        double sqHA = sqrt(H / A);
        double exp_arg = exp(f94 * H * s2 / A);
        double erfc_v = erfc(f32 * s * sqHA);
        double G_a = srpi * (Fifteen * E + Six * C * (One + F * s2) * DHs + Four * B * DHs2 + Eight * A * DHs3)
                     / (Sixteen * DHs72) - f34 * pi * A12 * exp_arg * erfc_v;
        double d1sG_a = (One / r32) * srpi * (
            (r36 * (Two * H + d1sH * s) / (A12 * sqHA))
            + (One / DHs92) * (
                -Eight * A * d1sDHs * DHs3 - r105 * d1sDHs * E
                - r30 * C * d1sDHs * DHs * (One + s2 * F)
                + r12 * DHs2 * (-B * d1sDHs + C * s * (d1sF * s + Two * F)))
            - ((r54 * exp_arg * srpi * s * (Two * H + d1sH * s) * erfc_v) / A12));
        double G_b = (f1516 * srpi * s2) / DHs72;
        double d1sG_b = (Fifteen * srpi * s * (Four * DHs - Seven * d1sDHs * s)) / (r32 * DHs92);
        EG = -(f34 * pi + G_a) / G_b;
        d1sEG = (-Four * d1sG_a * G_b + d1sG_b * (Four * G_a + Three * pi)) / (Four * G_b * G_b);
    } else {
        EG = EGa1 + EGa2 * s2 + EGa3 * s4;
        d1sEG = Two * EGa2 * s + Four * EGa3 * s3;
    }

    double term2 = (DHs2 * B + DHs * C + Two * E + DHs * s2 * C * F + Two * s2 * EG) / (Two * DHs3);
    double d1sterm2 = (-Six * d1sDHs * (EG * s2 + E)
                       + DHs2 * (-d1sDHs * B + s * C * (d1sF * s + Two * F))
                       + Two * DHs * (Two * EG * s - d1sDHs * C + s2 * (d1sEG - d1sDHs * C * F)))
                      / (Two * DHs4);

    double term3 = -w * (Four * DHsw2 * B + Six * DHsw * C + Fifteen * E + Six * DHsw * s2 * C * F + Fifteen * s2 * EG)
                   / (Eight * DHs * DHsw52);
    double d1sterm3 = w * (Two * d1sDHs * DHsw * (Four * DHsw2 * B + Six * DHsw * C + Fifteen * E + Three * s2 * (Five * EG + Two * DHsw * C * F))
                           + DHs * (r75 * d1sDHs * (EG * s2 + E)
                                    + Four * DHsw2 * (d1sDHs * B - Three * s * C * (d1sF * s + Two * F))
                                    - Six * DHsw * (-Three * d1sDHs * C + s * (Ten * EG + Five * d1sEG * s - Three * d1sDHs * s * C * F))))
                      / (Sixteen * DHs2 * DHsw72);
    double d1rterm3 = (-Two * d1rw * DHsw * (Four * DHsw2 * B + Six * DHsw * C + Fifteen * E + Three * s2 * (Five * EG + Two * DHsw * C * F))
                       + w * d1rDHsw * (r75 * (EG * s2 + E) + Two * DHsw * (Two * DHsw * B + Nine * C + Nine * s2 * C * F)))
                      / (Sixteen * DHs * DHsw72);

    double term4 = -w3 * (DHsw * C + Five * E + DHsw * s2 * C * F + Five * s2 * EG) / (Two * DHs2 * DHsw52);
    double d1sterm4 = (w3 * (Four * d1sDHs * DHsw * (DHsw * C + Five * E + s2 * (Five * EG + DHsw * C * F))
                             + DHs * (r25 * d1sDHs * (EG * s2 + E)
                                      - Two * DHsw2 * s * C * (d1sF * s + Two * F)
                                      + DHsw * (Three * d1sDHs * C + s * (-r20 * EG - Ten * d1sEG * s + Three * d1sDHs * s * C * F)))))
                      / (Four * DHs3 * DHsw72);
    double d1rterm4 = (w2 * (-Six * d1rw * DHsw * (DHsw * C + Five * E + s2 * (Five * EG + DHsw * C * F))
                             + w * d1rDHsw * (r25 * (EG * s2 + E) + Three * DHsw * C * (One + s2 * F))))
                      / (Four * DHs2 * DHsw72);

    double term5 = -w5 * (E + s2 * EG) / (DHs3 * DHsw52);
    double d1sterm5 = (w5 * (Six * d1sDHs * DHsw * (EG * s2 + E)
                             + DHs * (-Two * DHsw * s * (Two * EG + d1sEG * s) + Five * d1sDHs * (EG * s2 + E))))
                      / (Two * DHs4 * DHsw72);
    double d1rterm5 = (w4 * Five * (EG * s2 + E) * (-Two * d1rw * DHsw + d1rDHsw * w)) / (Two * DHs3 * DHsw72);

    double t10 = 0.0, d1st10 = 0.0, d1rt10 = 0.0;
    if (s > 0.0 || w > 0.0) {
        t10 = f12 * A * log(Hsbw / DHsbw);
        double t10d1 = f12 * A * (One / Hsbw - One / DHsbw);
        d1st10 = d1sHsbw * t10d1;
        d1rt10 = d1rHsbw * t10d1;
    }

    double piexperf, expei;
    if (HsbwA94 < expfcutoff) {
        double ex = exp(HsbwA94);
        piexperf = pi * ex * erfc(HsbwA9412);
        expei = ex * (-dev_expint1(HsbwA94));
    } else {
        piexperf = pi * (One / (srpi * HsbwA9412)
                         - One / (Two * sqrt(pi * HsbwA943))
                         + Three / (Four * sqrt(pi * HsbwA945)));
        expei = -(One / HsbwA94) * (HsbwA942 + expei1 * HsbwA94 + expei2)
                / (HsbwA942 + expei3 * HsbwA94 + expei4);
    }

    double piexperfd1 = -(Three * srpi * sqrt(Hsbw / A)) / (Two * Hsbw) + (Nine * piexperf) / (Four * A);
    double d1spiexperf = d1sHsbw * piexperfd1;
    double d1rpiexperf = d1rHsbw * piexperfd1;
    double expeid1 = f14 * (Four / Hsbw + (Nine * expei) / A);
    double d1sexpei = d1sHsbw * expeid1;
    double d1rexpei = d1rHsbw * expeid1;

    if (w == Zero) {
        double t1 = -f12 * A * expei;
        double d1st1 = -f12 * A * d1sexpei;
        double d1rt1 = -f12 * A * d1rexpei;
        if (s > 0.0) {
            Fx_wpbe = X * (t1 + t10 + term2);
            d1sfx = X * (d1st1 + d1st10 + d1sterm2);
            d1rfx = X * (d1rt1 + d1rt10);
        } else {
            Fx_wpbe = 1.0;
            d1sfx = 0.0;
            d1rfx = 0.0;
        }
    } else if (w > wcutoff) {
        double term1 = -f12 * A * (expei + log(DHsbw) - log(Hsbw));
        double term1d1 = -A / (Two * DHsbw) - f98 * expei;
        double d1sterm1 = d1sHsbw * term1d1;
        double d1rterm1 = d1rHsbw * term1d1;
        Fx_wpbe = X * (term1 + term2 + term3 + term4 + term5);
        d1sfx = X * (d1sterm1 + d1sterm2 + d1sterm3 + d1sterm4 + d1sterm5);
        d1rfx = X * (d1rterm1 + d1rterm3 + d1rterm4 + d1rterm5);
    } else {
        double np1 = -f32 * ea1 * A12 * w + r27 * ea3 * w3 / (Eight * A12)
                     - r243 * ea5 * w5 / (r32 * A32) + r2187 * ea7 * w7 / (r128 * A52);
        double d1rnp1 = -f32 * ea1 * d1rw * A12 + (r81 * ea3 * d1rw * w2) / (Eight * A12)
                        - (r1215 * ea5 * d1rw * w4) / (r32 * A32)
                        + (r15309 * ea7 * d1rw * w6) / (r128 * A52);
        double np2 = -A + f94 * ea2 * w2 - r81 * ea4 * w4 / (Sixteen * A)
                     + r729 * ea6 * w6 / (r64 * A2) - r6561 * ea8 * w8 / (r256 * A3);
        double d1rnp2 = f12 * (Nine * ea2 * d1rw * w)
                        - (r81 * ea4 * d1rw * w3) / (Four * A)
                        + (r2187 * ea6 * d1rw * w5) / (r32 * A2)
                        - (r6561 * ea8 * d1rw * w7) / (r32 * A3);

        double t1 = f12 * (np1 * piexperf + np2 * expei);
        double d1st1 = f12 * (d1spiexperf * np1 + d1sexpei * np2);
        double d1rt1 = f12 * (d1rnp2 * expei + d1rpiexperf * np1 + d1rexpei * np2 + d1rnp1 * piexperf);

        double f2 = f12 * ea1 * srpi * A / DHsbw12;
        double f2d1 = -ea1 * srpi * A / (Four * DHsbw32);
        double d1sf2 = d1sHsbw * f2d1, d1rf2 = d1rHsbw * f2d1;

        double f3 = f12 * ea2 * A / DHsbw;
        double f3d1 = -ea2 * A / (Two * DHsbw2);
        double d1sf3 = d1sHsbw * f3d1, d1rf3 = d1rHsbw * f3d1;

        double f4 = ea3 * srpi * (-f98 / Hsbw12 + f14 * A / DHsbw32);
        double f4d1 = ea3 * srpi * ((Nine / (Sixteen * Hsbw32)) - (Three * A / (Eight * DHsbw52)));
        double d1sf4 = d1sHsbw * f4d1, d1rf4 = d1rHsbw * f4d1;

        double f5 = ea4 * (One / r128) * (-r144 / Hsbw + r64 * A / DHsbw2);
        double f5d1 = ea4 * ((f98 / Hsbw2) - (A / DHsbw3));
        double d1sf5 = d1sHsbw * f5d1, d1rf5 = d1rHsbw * f5d1;

        double f6 = ea5 * (Three * srpi * (Three * DHsbw52 * (Nine * Hsbw - Two * A) + Four * Hsbw32 * A2))
                    / (r32 * DHsbw52 * Hsbw32 * A);
        double f6d1 = ea5 * srpi * ((r27 / (r32 * Hsbw52)) - (r81 / (r64 * Hsbw32 * A)) - ((Fifteen * A) / (Sixteen * DHsbw72)));
        double d1sf6 = d1sHsbw * f6d1, d1rf6 = d1rHsbw * f6d1;

        double f7 = ea6 * (((r32 * A) / DHsbw3 + (-r36 + (r81 * s2 * H) / A) / Hsbw2)) / r32;
        double d1sf7 = ea6 * (Three * (r27 * d1sH * DHsbw4 * Hsbw * s2
                                       + Eight * d1sHsbw * A * (Three * DHsbw4 - Four * Hsbw3 * A)
                                       + r54 * DHsbw4 * s * (Hsbw - d1sHsbw * s) * H))
                       / (r32 * DHsbw4 * Hsbw3 * A);
        double d1rf7 = ea6 * d1rHsbw * ((f94 / Hsbw3) - ((Three * A) / DHsbw4) - ((r81 * s2 * H) / (Sixteen * Hsbw3 * A)));

        double f8 = ea7 * (-Three * srpi * (-r40 * Hsbw52 * A3 + Nine * DHsbw72 * (r27 * Hsbw2 - Six * Hsbw * A + Four * A2)))
                    / (r128 * DHsbw72 * Hsbw52 * A2);
        double f8d1 = ea7 * srpi * ((r135 / (r64 * Hsbw72)) + (r729 / (r256 * Hsbw32 * A2))
                                    - (r243 / (r128 * Hsbw52 * A)) - ((r105 * A) / (r32 * DHsbw92)));
        double d1sf8 = d1sHsbw * f8d1, d1rf8 = d1rHsbw * f8d1;

        double f9 = (r324 * ea6 * eb1 * DHsbw4 * Hsbw * A
                     + ea8 * (r384 * Hsbw3 * A3 + DHsbw4 * (-r729 * Hsbw2 + r324 * Hsbw * A - r288 * A2)))
                    / (r128 * DHsbw4 * Hsbw3 * A2);
        double Hsbw4 = Hsbw2 * Hsbw2;
        double f9d1 = -((r81 * ea6 * eb1) / (Sixteen * Hsbw3 * A))
                      + ea8 * ((r27 / (Four * Hsbw4)) + (r729 / (r128 * Hsbw2 * A2))
                               - (r81 / (Sixteen * Hsbw3 * A)) - ((r12 * A) / DHsbw5));
        double d1sf9 = d1sHsbw * f9d1, d1rf9 = d1rHsbw * f9d1;

        double t2t9 = f2 * w + f3 * w2 + f4 * w3 + f5 * w4 + f6 * w5 + f7 * w6 + f8 * w7 + f9 * w8;
        double d1st2t9 = d1sf2 * w + d1sf3 * w2 + d1sf4 * w3 + d1sf5 * w4 + d1sf6 * w5 + d1sf7 * w6 + d1sf8 * w7 + d1sf9 * w8;
        double d1rt2t9 = d1rw * f2 + d1rf2 * w + Two * d1rw * f3 * w + d1rf3 * w2
                         + Three * d1rw * f4 * w2 + d1rf4 * w3 + Four * d1rw * f5 * w3 + d1rf5 * w4
                         + Five * d1rw * f6 * w4 + d1rf6 * w5 + Six * d1rw * f7 * w5 + d1rf7 * w6
                         + Seven * d1rw * f8 * w6 + d1rf8 * w7 + Eight * d1rw * f9 * w7 + d1rf9 * w8;

        double term1 = t1 + t2t9 + t10;
        double d1sterm1 = d1st1 + d1st2t9 + d1st10;
        double d1rterm1 = d1rt1 + d1rt2t9 + d1rt10;

        Fx_wpbe = X * (term1 + term2 + term3 + term4 + term5);
        d1sfx = X * (d1sterm1 + d1sterm2 + d1sterm3 + d1sterm4 + d1sterm5);
        d1rfx = X * (d1rterm1 + d1rterm3 + d1rterm4 + d1rterm5);
    }
}

__device__ __forceinline__ void dev_pbexsr(
    double rho, double grho2, double omega,
    double& sxsr, double& v1xsr, double& v2xsr
) {
    constexpr double us = 0.161620459673995492;
    constexpr double ax = -0.738558766382022406;
    constexpr double f1 = -1.10783814957303361;
    constexpr double alpha = 2.0 / 3.0;
    double rs = cbrt(rho);
    double vx = (4.0 / 3.0) * f1 * alpha * rs;
    double rr = 1.0 / (rho * rs);
    double ex = ax / rr;
    double s2 = grho2 * rr * rr * us * us;
    double s = sqrt(s2);
    if (s > 8.3) s = 8.572844 - 18.796223 / s2;
    double fx = 0.0, d1x = 0.0, d2x = 0.0;
    dev_wpbe_analy_erfc_approx_grad(rho, s, omega, fx, d1x, d2x);
    sxsr = ex * fx;
    double dsdn = -(4.0 / 3.0) * s / rho;
    v1xsr = vx * fx + (dsdn * d2x + d1x) * ex;
    double dsdg = us * rr;
    v2xsr = ex * (1.0 / sqrt(grho2)) * dsdg * d2x;
}

// ----------------------------------------------------------------------------
// 2. Exact QE Real Spherical Harmonics (ylmr2.f90) & qvan2(q + G) on GPU
// ----------------------------------------------------------------------------
__device__ __forceinline__ void dev_ylmr2_all(int lmax, double gx, double gy, double gz, double* ylm) {
    constexpr double eps = 1.0e-9;
    constexpr double fpi = 12.56637061435917295385;
    constexpr double pi = 3.14159265358979323846;
    double gg = gx * gx + gy * gy + gz * gz;
    double gmod = sqrt(gg);
    double cost = (gmod < eps) ? 0.0 : (gz / gmod);
    double sent = sqrt(fmax(0.0, 1.0 - cost * cost));

    // Q(l, m) stored at 0-based index (l*l + 2*m) matching Fortran (l^2 + 1 + 2*m) - 1
    ylm[0] = 1.0;
    if (lmax >= 1) {
        ylm[1] = cost;
        ylm[3] = -sent * 0.70710678118654752440;
    }
    for (int l = 2; l <= lmax; ++l) {
        for (int m = 0; m <= l - 2; ++m) {
            int lm = l * l + 2 * m;
            int lm1 = (l - 1) * (l - 1) + 2 * m;
            int lm2 = (l - 2) * (l - 2) + 2 * m;
            double d1 = sqrt((double)(l * l - m * m));
            double d2 = sqrt((double)((l - 1) * (l - 1) - m * m));
            ylm[lm] = cost * (double)(2 * l - 1) / d1 * ylm[lm1] - (d2 / d1) * ylm[lm2];
        }
        int lm = l * l + 2 * l;
        int lm1 = lm - 2;
        int lm2 = (l - 1) * (l - 1) + 2 * (l - 1);
        ylm[lm1] = cost * sqrt((double)(2 * l - 1)) * ylm[lm2];
        ylm[lm] = -sqrt((double)(2 * l - 1)) / sqrt((double)(2 * l)) * sent * ylm[lm2];
    }

    double phi;
    if (gx > eps) phi = atan(gy / gx);
    else if (gx < -eps) phi = atan(gy / gx) + pi;
    else phi = (gy >= 0.0) ? (0.5 * pi) : (-0.5 * pi);

    ylm[0] /= sqrt(fpi);
    int lm = 0;
    for (int l = 1; l <= lmax; ++l) {
        double c = sqrt((double)(2 * l + 1) / fpi);
        lm += 1;
        ylm[lm] = c * ylm[lm];
        for (int m = 1; m <= l; ++m) {
            lm += 2;
            double qval = ylm[lm];
            ylm[lm - 1] = c * 1.41421356237309504880 * qval * cos((double)m * phi);
            ylm[lm]     = c * 1.41421356237309504880 * qval * sin((double)m * phi);
        }
    }
}

// Compute Q_ij(q + G) for all species nt, ijh, ig on GPU (exact match to QE qvan2.f90!)
__global__ void k_batched_exx_qgm_q(
    int nsp, int ngm, int nhm, int nh_tri, int lmaxq, int nlx, int nqxq, int nb_tri, int mx_lpl, int ap_n1,
    double tpiba, double omega, double dq,
    double qx, double qy, double qz,       // xk - xkq (in tpiba units, matching QE qvan_init(xkq, xk)!)
    const double* __restrict__ g_vec,      // [ngm * 3]
    const int* __restrict__ tvanp_all,     // [nsp]
    const int* __restrict__ nh_all,        // [nsp]
    const int* __restrict__ indv,          // [nsp * nhm] 0-based
    const int* __restrict__ nhtolm,        // [nsp * nhm] 0-based
    const int* __restrict__ lpx,           // [nlx * nlx]
    const int* __restrict__ lpl,           // [mx_lpl * nlx * nlx] 0-based
    const double* __restrict__ ap,         // [nlx * nlx * ap_n1]
    const double* __restrict__ tab_qrad,   // [nsp * lmaxq * nb_tri * nqxq]
    double2* __restrict__ qgm_q            // [nsp * nh_tri * ngm]
) {
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig >= ngm) return;

    double vx = qx + g_vec[3 * ig + 0];
    double vy = qy + g_vec[3 * ig + 1];
    double vz = qz + g_vec[3 * ig + 2];
    double qmod = sqrt(vx * vx + vy * vy + vz * vz) * tpiba;

    double ylm[49];
    dev_ylmr2_all(lmaxq - 1, vx, vy, vz, ylm);

    double dqi = 1.0 / dq;
    double qm = qmod * dqi;
    int i0 = (int)qm;
    if (i0 < 0) i0 = 0;
    if (i0 + 3 >= nqxq) i0 = nqxq - 4;
    double px = qm - (double)((int)qm);
    double ux = 1.0 - px, vx_ = 2.0 - px, wx = 3.0 - px;
    double uvx = ux * vx_ * (1.0 / 6.0);
    double pwx = px * wx * 0.5;
    double inv_om = 1.0 / omega;

    for (int nt = 0; nt < nsp; ++nt) {
        if (!tvanp_all[nt]) continue;
        int nh_a = nh_all[nt];
        int ijh = 0;
        for (int ih = 0; ih < nh_a; ++ih) {
            int nb = indv[nt * nhm + ih];
            int ivl = nhtolm[nt * nhm + ih];
            for (int jh = ih; jh < nh_a; ++jh, ++ijh) {
                int mb = indv[nt * nhm + jh];
                int jvl = nhtolm[nt * nhm + jh];
                int ijv = (nb >= mb) ? (nb * (nb + 1) / 2 + mb) : (mb * (mb + 1) / 2 + nb);
                // Fortran lpx(ivl, jvl) -> col-major index jvl * nlx + ivl
                int nlm = lpx[jvl * nlx + ivl];
                double qre = 0.0, qim = 0.0;
                for (int lm = 0; lm < nlm; ++lm) {
                    // Fortran lpl(ivl, jvl, lm+1) -> ((lm * nlx) + jvl) * nlx + ivl
                    int lp = lpl[(lm * nlx + jvl) * nlx + ivl]; // 0-based (0..48)
                    int lp1 = lp + 1;
                    int l0; double sig; int is_im;
                    if (lp1 == 1)      { l0 = 0; sig =  1.0; is_im = 0; }
                    else if (lp1 <= 4) { l0 = 1; sig = -1.0; is_im = 1; }
                    else if (lp1 <= 9) { l0 = 2; sig = -1.0; is_im = 0; }
                    else if (lp1 <= 16){ l0 = 3; sig =  1.0; is_im = 1; }
                    else if (lp1 <= 25){ l0 = 4; sig =  1.0; is_im = 0; }
                    else if (lp1 <= 36){ l0 = 5; sig = -1.0; is_im = 1; }
                    else               { l0 = 6; sig = -1.0; is_im = 0; }
                    // Fortran ap(lp1, ivl+1, jvl+1) -> (jvl * nlx + ivl) * ap_n1 + lp
                    sig *= ap[(jvl * nlx + ivl) * ap_n1 + lp];
                    // Fortran tab_qrad(i, ijv+1, l0+1, nt+1)
                    const double* qr = tab_qrad + (((long long)nt * lmaxq + l0) * nb_tri + ijv) * nqxq;
                    double work = (qr[i0] * uvx * wx + qr[i0 + 1] * pwx * vx_
                                 - qr[i0 + 2] * pwx * ux + qr[i0 + 3] * px * uvx) * inv_om;
                    double contrib = sig * ylm[lp] * work;
                    if (is_im) qim += contrib;
                    else       qre += contrib;
                }
                qgm_q[((long long)nt * nh_tri + ijh) * ngm + ig] = make_double2(qre, qim);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Batched EXX Wavefunction & USPP Becp Symmetry Rotation
// ----------------------------------------------------------------------------
// Scatter evc[B, nks, nbnd, npol, npwx] onto EXX FFT grid [B * nks * nocc * npol, nnr]
// using igk_idx3d_p (on dfftp, which equals dffts when !doublegrid)!
__global__ void k_batched_exx_scatter_evc(
    int B, int nks, int nbnd, int nocc, int npol, int npwx, int nnr,
    const int* __restrict__ active_b,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_idx3d_p, // [k_slots * nks * npwx] -> [0..nnr)
    int shared_k_grid,
    const double2* __restrict__ evc_all, // [B * nks * nbnd * npol * npwx]
    double2* __restrict__ psi_ibz_r      // [B * nks * nocc * npol * nnr] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nks * nocc * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    rem /= npol;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int k = (int)(rem % nks);
    int b = (int)(rem / nks);
    if (!active_b[b]) return;

    int bk = b * nks + k;
    if (ig >= ngk_all[bk]) return;
    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_p[(long long)k_slot * npwx + ig];
    int kdim = npol * npwx;
    double2 val = evc_all[((long long)bk * nbnd + ib) * kdim + s * npwx + ig];
    psi_ibz_r[(((long long)bk * nocc + ib) * npol + s) * nnr + idx3d] = val;
}

// Rotate psi_ibz_r[B, nks, nocc, npol, nnr] -> exxbuff[B, nkqs, nocc, npol, nnr]
// Exact match to PW/src/exx_std.f90:240-296 (including noncolin d_spin & time-reversal!)
__global__ void k_batched_exx_rotate_wfc(
    int B, int nks, int nkqs, int nocc, int npol, int nnr,
    const int* __restrict__ active_b,
    const int* __restrict__ index_xk,    // [nkqs] 0-based
    const int* __restrict__ index_sym,   // [nkqs] signed 1-based (+isym or -isym)
    const int* __restrict__ rir,         // [nsym * nnr] 0-based (Fortran (nnr, nsym))
    const double2* __restrict__ d_spin,  // [nsym * 4] (Fortran (2, 2, nsym)) or nullptr
    const double2* __restrict__ psi_ibz_r, // [B * nks * nocc * npol * nnr]
    double2* __restrict__ exxbuff          // [B * nkqs * nocc * npol * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nkqs * nocc * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    long long rem = tid / nnr;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ikq = (int)(rem % nkqs);
    int b = (int)(rem / nkqs);
    if (!active_b[b]) return;

    int ik = index_xk[ikq];
    int isym_s = index_sym[ikq];
    int isym = abs(isym_s) - 1;  // 0-based
    int ir_src = rir[(long long)isym * nnr + ir];

    if (npol == 1) {
        double2 v = psi_ibz_r[((long long)(b * nks + ik) * nocc + ib) * nnr + ir_src];
        if (isym_s < 0) v.y = -v.y;
        exxbuff[((long long)(b * nkqs + ikq) * nocc + ib) * nnr + ir] = v;
    } else {
        long long src0 = (((long long)(b * nks + ik) * nocc + ib) * 2 + 0) * nnr + ir_src;
        long long src1 = (((long long)(b * nks + ik) * nocc + ib) * 2 + 1) * nnr + ir_src;
        double2 p0 = psi_ibz_r[src0];
        double2 p1 = psi_ibz_r[src1];
        // Fortran: psic(ipol) = sum_jpol conj(d_spin(jpol, ipol, isym)) * temp(rir, jpol)
        // Col-major d_spin(jpol, ipol, isym) -> isym*4 + ipol*2 + jpol
        const double2* ds = d_spin + isym * 4;
        double2 r0 = cadd(cmul(cconj(ds[0 * 2 + 0]), p0), cmul(cconj(ds[0 * 2 + 1]), p1));
        double2 r1 = cadd(cmul(cconj(ds[1 * 2 + 0]), p0), cmul(cconj(ds[1 * 2 + 1]), p1));
        long long dst0 = (((long long)(b * nkqs + ikq) * nocc + ib) * 2 + 0) * nnr + ir;
        long long dst1 = (((long long)(b * nkqs + ikq) * nocc + ib) * 2 + 1) * nnr + ir;
        if (isym_s > 0) {
            exxbuff[dst0] = r0;
            exxbuff[dst1] = r1;
        } else {
            // Time reversal: spin 0 -> conj(r1), spin 1 -> -conj(r0)
            exxbuff[dst0] = make_double2(r1.x, -r1.y);
            exxbuff[dst1] = make_double2(-r0.x, r0.y);
        }
    }
}

// Rotate USPP becxx0[B, nks, nocc, nkb] -> becxx[B, nkqs, nocc, nkb] (exact us_exx.f90:becp_rotate_k)
__global__ void k_batched_exx_rotate_becxx(
    int B, int nks, int nkqs, int nocc, int nkb, int nat, int nhm, int nsym,
    const int* __restrict__ active_b,
    const int* __restrict__ index_xk,     // [nkqs]
    const int* __restrict__ index_sym,    // [nkqs] signed 1-based
    const double* __restrict__ xk_all,    // [nks * 3]
    const double* __restrict__ xkq_all,   // [nkqs * 3]
    const double* __restrict__ tau_all,   // [B * nat * 3]
    const int* __restrict__ ityp_all,     // [nat]
    const int* __restrict__ nh_all,       // [nsp]
    const int* __restrict__ ofs_all,      // [nat]
    const int* __restrict__ nhtol,        // [nsp * nhm]
    const int* __restrict__ nhtolm,       // [nsp * nhm] 0-based
    const int* __restrict__ irt,          // [nat * nsym] (Fortran irt(isym, ia)) 0-based
    const double* __restrict__ d1,        // [nsym * 9]
    const double* __restrict__ d2,        // [nsym * 25]
    const double* __restrict__ d3,        // [nsym * 49]
    const double2* __restrict__ becxx0,   // [B * nks * nocc * nkb]
    double2* __restrict__ becxx           // [B * nkqs * nocc * nkb]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nkqs * nocc * nat;
    if (tid >= total) return;

    int ia = (int)(tid % nat);
    long long rem = tid / nat;
    int ib = (int)(rem % nocc);
    rem /= nocc;
    int ikq = (int)(rem % nkqs);
    int b = (int)(rem / nkqs);
    if (!active_b[b]) return;

    int ik = index_xk[ikq];
    int isym_s = index_sym[ikq];
    int isym = abs(isym_s) - 1;
    int sgn = (isym_s > 0) ? 1 : -1;

    const double2* b0 = becxx0 + ((long long)(b * nks + ik) * nocc + ib) * nkb;
    double2* bdst = becxx + ((long long)(b * nkqs + ikq) * nocc + ib) * nkb;
    int nt = ityp_all[ia];
    int nh_a = nh_all[nt];

    if (isym == 0) {
        int ofs = ofs_all[ia];
        for (int ih = 0; ih < nh_a; ++ih) {
            double2 v = b0[ofs + ih];
            bdst[ofs + ih] = (sgn > 0) ? v : make_double2(v.x, -v.y);
        }
        return;
    }

    int ma = irt[(long long)ia * nsym + isym];
    const double* tb = tau_all + (long long)b * nat * 3;
    const double* xk0 = xk_all + 3 * ik;
    const double* xk1 = xkq_all + 3 * ikq;
    double d_ia = tb[3 * ia + 0] * xk0[0] + tb[3 * ia + 1] * xk0[1] + tb[3 * ia + 2] * xk0[2];
    double d_ma = tb[3 * ma + 0] * xk1[0] + tb[3 * ma + 1] * xk1[1] + tb[3 * ma + 2] * xk1[2];
    double phase = -TPI * ((double)sgn * d_ia - d_ma);
    double2 tf = make_double2(cos(phase), sin(phase));

    int ofs_ma = ofs_all[ma];
    int ofs_ia = ofs_all[ia];
    for (int ih = 0; ih < nh_a; ++ih) {
        int l_i = nhtol[nt * nhm + ih];
        int lm_i = nhtolm[nt * nhm + ih] + 1;  // 1-based matching QE
        int m_i = lm_i - l_i * l_i;            // 1..2*l_i+1
        double2 acc = make_double2(0.0, 0.0);
        int dim = 2 * l_i + 1;
        for (int m_o = 1; m_o <= dim; ++m_o) {
            int oh = ih - m_i + m_o;
            double dm = 1.0;
            if (l_i == 1)      dm = d1[isym * 9  + (m_i - 1) * 3 + (m_o - 1)];
            else if (l_i == 2) dm = d2[isym * 25 + (m_i - 1) * 5 + (m_o - 1)];
            else if (l_i == 3) dm = d3[isym * 49 + (m_i - 1) * 7 + (m_o - 1)];
            double2 bv = b0[ofs_ia + oh];
            if (sgn < 0) bv.y = -bv.y;
            double2 tv = cmul(tf, bv);
            acc.x += dm * tv.x;
            acc.y += dm * tv.y;
        }
        bdst[ofs_ma + ih] = acc;
    }
}

// ----------------------------------------------------------------------------
// 4. Batched Pair-Density, Coulomb Convolution, USPP EXX, and Accumulation
// ----------------------------------------------------------------------------
// Form pair densities rhoc[p, r] = sum_s conj(exxbuff[b, ikq, m, s, r]) * psi_r[b, k, i, s, r] / omega
__global__ void k_batched_exx_pair_rho(
    int n_pairs, int nnr, int npol, int nks, int nkqs, int nbnd, int nocc,
    const int* __restrict__ pair_b,
    const int* __restrict__ pair_k,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_ikq,
    const int* __restrict__ pair_m,
    const double* __restrict__ omega_b,
    const double2* __restrict__ psi_r_all, // [B * nks * nbnd * npol * nnr]
    const double2* __restrict__ exxbuff,   // [B * nkqs * nocc * npol * nnr]
    double2* __restrict__ rhoc_buf         // [n_pairs * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_pairs * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    int p = (int)(tid / nnr);
    int b = pair_b[p], k = pair_k[p], i = pair_i[p], ikq = pair_ikq[p], m = pair_m[p];
    double inv_om = 1.0 / omega_b[b];

    if (npol == 1) {
        double2 phi = exxbuff[((long long)(b * nkqs + ikq) * nocc + m) * nnr + ir];
        double2 psi = psi_r_all[((long long)(b * nks + k) * nbnd + i) * nnr + ir];
        double2 pr = cmul(cconj(phi), psi);
        rhoc_buf[tid] = make_double2(pr.x * inv_om, pr.y * inv_om);
    } else {
        double2 phi0 = exxbuff[(((long long)(b * nkqs + ikq) * nocc + m) * 2 + 0) * nnr + ir];
        double2 phi1 = exxbuff[(((long long)(b * nkqs + ikq) * nocc + m) * 2 + 1) * nnr + ir];
        double2 psi0 = psi_r_all[(((long long)(b * nks + k) * nbnd + i) * 2 + 0) * nnr + ir];
        double2 psi1 = psi_r_all[(((long long)(b * nks + k) * nbnd + i) * 2 + 1) * nnr + ir];
        double2 pr = cadd(cmul(cconj(phi0), psi0), cmul(cconj(phi1), psi1));
        rhoc_buf[tid] = make_double2(pr.x * inv_om, pr.y * inv_om);
    }
}

// Add USPP pair augmentation in G-space (exact match to us_exx.f90:addusxx_g):
// rhoc_fft[p, g_idx3d[ig]] = rhoc_fft[p, g_idx3d[ig]] * inv_N + sum_{na, ih, jh} eigqts*eigts * conj(becphi[ih]) * becpsi[jh] * qgm_q[nt, ijh, ig]
// NOTE: Also normalizes FFT by inv_N = 1/nnr (for BOTH NC and USPP!)
__global__ void k_batched_exx_addusxx_and_coulomb(
    int n_pairs, int ngm, int nnr, int nks, int nkqs, int nbnd, int nocc, int nkb, int nat, int nh_tri,
    int okvan, int nq1, int nq2, int nq3, int nqs, int x_gamma_extrap,
    double erfc_scrlen, double erf_scrlen, double yukawa, double gau_scrlen, double exxdiv, double grid_factor,
    double inv_N,
    double at0, double at1, double at2, double at3, double at4, double at5, double at6, double at7, double at8,
    const int* __restrict__ pair_b,
    const int* __restrict__ pair_k,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_ikq,
    const int* __restrict__ pair_m,
    const int* __restrict__ index_xk,       // [nkqs]
    const double* __restrict__ xk_all,      // [nks * 3]
    const double* __restrict__ xkq_all,     // [nkqs * 3]
    const double* __restrict__ tpiba2_b,    // [B]
    const double* __restrict__ g_vec,       // [ngm * 3]
    const int* __restrict__ g_idx3d,        // [ngm]
    const double* __restrict__ x_occ_all,   // [B * nks * nocc] (= wg / wk)
    // USPP inputs (nullptr when !okvan)
    const double* __restrict__ tau_all,     // [B * nat * 3]
    const int* __restrict__ ityp_all,       // [nat]
    const int* __restrict__ tvanp_all,      // [nsp]
    const int* __restrict__ nh_all,         // [nsp]
    const int* __restrict__ ofs_all,        // [nat]
    const double2* __restrict__ becpsi_all, // [B * nks * nbnd * nkb]
    const double2* __restrict__ becxx_all,  // [B * nkqs * nocc * nkb]
    const double2* __restrict__ qgm_q_all,  // [q_stride * nsp * nh_tri * ngm] (indexed by pair_q_slot[p])
    const int* __restrict__ pair_q_slot,    // [n_pairs]
    const double2* __restrict__ rhoc_fft,   // [n_pairs * nnr] (after forward FFT)
    double2* __restrict__ vc_fft            // [n_pairs * nnr] (zeroed before!)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_pairs * ngm;
    if (tid >= total) return;

    int ig = (int)(tid % ngm);
    int p = (int)(tid / ngm);
    int b = pair_b[p], k = pair_k[p], i = pair_i[p], ikq = pair_ikq[p], m = pair_m[p];
    int ik_occ = index_xk[ikq];
    double occ_w = x_occ_all[((long long)b * nks + ik_occ) * nocc + m] / (double)nqs;
    if (fabs(occ_w) <= 1.0e-12) return;

    int idx3d = g_idx3d[ig];
    double2 rho_g = rhoc_fft[(long long)p * nnr + idx3d];
    rho_g.x *= inv_N;
    rho_g.y *= inv_N;

    double qx = xk_all[3 * k + 0] - xkq_all[3 * ikq + 0];
    double qy = xk_all[3 * k + 1] - xkq_all[3 * ikq + 1];
    double qz = xk_all[3 * k + 2] - xkq_all[3 * ikq + 2];
    double qgx = qx + g_vec[3 * ig + 0];
    double qgy = qy + g_vec[3 * ig + 1];
    double qgz = qz + g_vec[3 * ig + 2];

    if (okvan && qgm_q_all != nullptr) {
        int qs = pair_q_slot[p];
        const double2* qgm_q = qgm_q_all + (long long)qs * (/*nsp handled below via nt*/ 0);
        // Note: qgm_q_all passed directly as single (k, ikq) q-slot when chunked per unique q!
        (void)qgm_q;
        const double* tb = tau_all + (long long)b * nat * 3;
        const double2* bpsi = becpsi_all + ((long long)(b * nks + k) * nbnd + i) * nkb;
        const double2* bphi = becxx_all + ((long long)(b * nkqs + ikq) * nocc + m) * nkb;
        for (int na = 0; na < nat; ++na) {
            int nt = ityp_all[na];
            if (!tvanp_all[nt]) continue;
            int nh_a = nh_all[nt], ofs = ofs_all[na];
            double arg = TPI * (qgx * tb[3 * na + 0] + qgy * tb[3 * na + 1] + qgz * tb[3 * na + 2]);
            double2 sf = make_double2(cos(arg), -sin(arg)); // eigqts * eigts
            double2 sum_q = make_double2(0.0, 0.0);
            int ijh = 0;
            for (int ih = 0; ih < nh_a; ++ih) {
                double2 bp_i = bphi[ofs + ih];
                double2 bs_i = bpsi[ofs + ih];
                for (int jh = ih; jh < nh_a; ++jh, ++ijh) {
                    double2 qv = qgm_q_all[((long long)nt * nh_tri + ijh) * ngm + ig];
                    double2 w;
                    if (ih == jh) {
                        w = cmul(cconj(bp_i), bs_i);
                    } else {
                        // (ih, jh) + (jh, ih) using Q_ij == Q_ji
                        w = cadd(cmul(cconj(bp_i), bpsi[ofs + jh]),
                                 cmul(cconj(bphi[ofs + jh]), bs_i));
                    }
                    sum_q = cadd(sum_q, cmul(qv, w));
                }
            }
            rho_g = cadd(rho_g, cmul(sf, sum_q));
        }
    }

    // Exact QE g2_convolution (exx_base.f90:846-906)
    double qq = (qgx * qgx + qgy * qgy + qgz * qgz) * tpiba2_b[b];
    double gf = 1.0;
    if (x_gamma_extrap) {
        double x0 = (qgx * at0 + qgy * at1 + qgz * at2) * (0.5 * (double)nq1);
        double x1 = (qgx * at3 + qgy * at4 + qgz * at5) * (0.5 * (double)nq2);
        double x2 = (qgx * at6 + qgy * at7 + qgz * at8) * (0.5 * (double)nq3);
        bool od0 = fabs(x0 - rint(x0)) < 1.0e-6;
        bool od1 = fabs(x1 - rint(x1)) < 1.0e-6;
        bool od2 = fabs(x2 - rint(x2)) < 1.0e-6;
        gf = (od0 && od1 && od2) ? 0.0 : grid_factor;
    }

    double fac = 0.0;
    if (gau_scrlen > 0.0) {
        fac = E2 * pow(PI / gau_scrlen, 1.5) * exp(-qq / (4.0 * gau_scrlen)) * gf;
    } else if (qq > 1.0e-8) {
        if (erfc_scrlen > 0.0) {
            fac = E2 * FPI / qq * (1.0 - exp(-qq / (4.0 * erfc_scrlen * erfc_scrlen))) * gf;
        } else if (erf_scrlen > 0.0) {
            fac = E2 * FPI / qq * exp(-qq / (4.0 * erf_scrlen * erf_scrlen)) * gf;
        } else {
            fac = E2 * FPI / (qq + yukawa) * gf;
        }
    } else {
        fac = -exxdiv;
        if (yukawa > 0.0 && !x_gamma_extrap) fac += E2 * FPI / (qq + yukawa);
        if (erfc_scrlen > 0.0 && !x_gamma_extrap) fac += E2 * PI / (erfc_scrlen * erfc_scrlen);
    }

    double sc = fac * occ_w;
    vc_fft[(long long)p * nnr + idx3d] = make_double2(rho_g.x * sc, rho_g.y * sc);
}

// USPP newdxx_g: accumulate deexx[b, k, i, ikb] += omega * sum_G vc(G) * exp(+i 2pi (q+G).tau) * conj(Q_ij(q+G)) * becphi[jkb]
// Launch: n_pairs * nkb blocks, 256 threads
__global__ void k_batched_exx_newdxx_g(
    int n_pairs, int ngm, int nnr, int nks, int nkqs, int nbnd, int nocc, int nkb, int nat, int nh_tri,
    const int* __restrict__ pair_b,
    const int* __restrict__ pair_k,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_ikq,
    const int* __restrict__ pair_m,
    const double* __restrict__ omega_b,
    const double* __restrict__ xk_all,
    const double* __restrict__ xkq_all,
    const double* __restrict__ g_vec,
    const int* __restrict__ g_idx3d,
    const double* __restrict__ tau_all,
    const int* __restrict__ ityp_all,
    const int* __restrict__ tvanp_all,
    const int* __restrict__ nh_all,
    const int* __restrict__ ofs_all,
    const double2* __restrict__ becxx_all,
    const double2* __restrict__ qgm_q_all, // [nsp * nh_tri * ngm]
    const double2* __restrict__ vc_fft,    // [n_pairs * nnr] (G-space before IFFT!)
    double2* __restrict__ deexx_all        // [B * nks * nbnd * nkb] (zeroed before)
) {
    int blk = blockIdx.x;
    int ikb = blk % nkb;
    int p = blk / nkb;
    if (p >= n_pairs) return;

    int na = 0;
    for (int a = 0; a < nat; ++a) {
        int ofs = ofs_all[a], nh_a = nh_all[ityp_all[a]];
        if (ikb >= ofs && ikb < ofs + nh_a) { na = a; break; }
    }
    int nt = ityp_all[na];
    if (!tvanp_all[nt]) return;
    int nh_a = nh_all[nt], ofs = ofs_all[na], ih = ikb - ofs;

    int b = pair_b[p], k = pair_k[p], i = pair_i[p], ikq = pair_ikq[p], m = pair_m[p];
    double qx = xk_all[3 * k + 0] - xkq_all[3 * ikq + 0];
    double qy = xk_all[3 * k + 1] - xkq_all[3 * ikq + 1];
    double qz = xk_all[3 * k + 2] - xkq_all[3 * ikq + 2];
    const double* tb = tau_all + (long long)b * nat * 3;
    double tx = tb[3 * na + 0], ty = tb[3 * na + 1], tz = tb[3 * na + 2];
    const double2* bphi = becxx_all + ((long long)(b * nkqs + ikq) * nocc + m) * nkb;
    const double2* vcp = vc_fft + (long long)p * nnr;

    double sre = 0.0, sim = 0.0;
    for (int ig = threadIdx.x; ig < ngm; ig += blockDim.x) {
        double2 vc_g = vcp[g_idx3d[ig]];
        double arg = TPI * ((qx + g_vec[3 * ig + 0]) * tx
                          + (qy + g_vec[3 * ig + 1]) * ty
                          + (qz + g_vec[3 * ig + 2]) * tz);
        // conj(aux2) = vc_g * conj(eigqts * eigts) = vc_g * exp(+i 2pi (q+G).tau)
        double2 sf_c = make_double2(cos(arg), sin(arg));
        double2 v_sf = cmul(vc_g, sf_c);
        double2 qsum = make_double2(0.0, 0.0);
        for (int jh = 0; jh < nh_a; ++jh) {
            int ii = (ih <= jh) ? ih : jh;
            int jj = (ih <= jh) ? jh : ih;
            int ijh = jj + ii * (2 * nh_a - ii - 1) / 2;
            double2 qv = qgm_q_all[((long long)nt * nh_tri + ijh) * ngm + ig];
            qsum = cadd(qsum, cmul(bphi[ofs + jh], cconj(qv)));
        }
        double2 pr = cmul(v_sf, qsum);
        sre += pr.x;
        sim += pr.y;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sre += __shfl_down_sync(0xffffffff, sre, off);
        sim += __shfl_down_sync(0xffffffff, sim, off);
    }
    __shared__ double sm_r[32], sm_i[32];
    if ((threadIdx.x & 31) == 0) { sm_r[threadIdx.x >> 5] = sre; sm_i[threadIdx.x >> 5] = sim; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tr = 0.0, ti = 0.0;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) { tr += sm_r[w]; ti += sm_i[w]; }
        double om = omega_b[b];
        long long dst = ((long long)(b * nks + k) * nbnd + i) * nkb + ikb;
        atomicAdd(&deexx_all[dst].x, om * tr);
        atomicAdd(&deexx_all[dst].y, om * ti);
    }
}

// Accumulate result_r[b, k, i, s, r] += vc_r[p, r] * exxbuff[b, ikq, m, s, r]
__global__ void k_batched_exx_accum_vx(
    int n_pairs, int nnr, int npol, int nks, int nkqs, int nbnd, int nocc,
    const int* __restrict__ pair_b,
    const int* __restrict__ pair_k,
    const int* __restrict__ pair_i,
    const int* __restrict__ pair_ikq,
    const int* __restrict__ pair_m,
    const double2* __restrict__ vc_r,      // [n_pairs * nnr]
    const double2* __restrict__ exxbuff,   // [B * nkqs * nocc * npol * nnr]
    double2* __restrict__ result_r         // [B * nks * nbnd * npol * nnr]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_pairs * npol * nnr;
    if (tid >= total) return;

    int ir = (int)(tid % nnr);
    long long rem = tid / nnr;
    int s = (int)(rem % npol);
    int p = (int)(rem / npol);

    int b = pair_b[p], k = pair_k[p], i = pair_i[p], ikq = pair_ikq[p], m = pair_m[p];
    double2 vc = vc_r[(long long)p * nnr + ir];
    double2 phi = exxbuff[(((long long)(b * nkqs + ikq) * nocc + m) * npol + s) * nnr + ir];
    double2 pr = cmul(vc, phi);
    long long dst = (((long long)(b * nks + k) * nbnd + i) * npol + s) * nnr + ir;
    atomicAdd(&result_r[dst].x, pr.x);
    atomicAdd(&result_r[dst].y, pr.y);
}

// Gather V_X|psi> from FFT grid scaled by -exx_fraction / nnr into vxpsi[B, nks, nbnd, npol, npwx]
__global__ void k_batched_exx_gather_vx(
    int B, int nks, int nbnd, int npol, int npwx, int nnr,
    double neg_alpha_invN,
    const int* __restrict__ active_b,
    const int* __restrict__ ngk_all,
    const int* __restrict__ igk_idx3d_p,
    int shared_k_grid,
    const double2* __restrict__ result_g,  // [B * nks * nbnd * npol * nnr]
    double2* __restrict__ vxpsi            // [B * nks * nbnd * npol * npwx]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nks * nbnd * npol * npwx;
    if (tid >= total) return;

    int ig = (int)(tid % npwx);
    long long rem = tid / npwx;
    int s = (int)(rem % npol);
    rem /= npol;
    int ib = (int)(rem % nbnd);
    rem /= nbnd;
    int k = (int)(rem % nks);
    int b = (int)(rem / nks);
    if (!active_b[b]) return;

    int bk = b * nks + k;
    int kdim = npol * npwx;
    long long dst = ((long long)bk * nbnd + ib) * kdim + s * npwx + ig;
    if (ig >= ngk_all[bk]) {
        vxpsi[dst] = make_double2(0.0, 0.0);
        return;
    }
    int k_slot = shared_k_grid ? k : bk;
    int idx3d = igk_idx3d_p[(long long)k_slot * npwx + ig];
    double2 v = result_g[(((long long)bk * nbnd + ib) * npol + s) * nnr + idx3d];
    vxpsi[dst] = make_double2(v.x * neg_alpha_invN, v.y * neg_alpha_invN);
}

// Hermitize & negate M = -psi^H @ (V_X psi) for ACE eigendecomp (positive semidefinite!)
// and compute exact fock2[b] = sum_{k, i} wg[b, k, i] * Re(<psi|V_X|psi>)!
__global__ void k_batched_ace_prepare_m(
    int B, int nks, int nbnd,
    const int* __restrict__ active_b,
    const double* __restrict__ wg_all,     // [B * nks * nbnd]
    double2* __restrict__ mexx,            // [B * nks * nbnd * nbnd] (input: psi^H vxpsi, output: -M Hermitian)
    double* __restrict__ fock_b            // [B] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nks * nbnd * nbnd;
    if (tid >= total) return;

    int i = (int)(tid % nbnd);
    long long rem = tid / nbnd;
    int j = (int)(rem % nbnd);
    rem /= nbnd;
    int k = (int)(rem % nks);
    int b = (int)(rem / nks);
    if (!active_b[b] || i > j) return;

    long long base = (long long)(b * nks + k) * nbnd * nbnd;
    if (i == j) {
        double v = mexx[base + (long long)i * nbnd + i].x; // <psi_i | V_X | psi_i> (negative!)
        double w = wg_all[((long long)b * nks + k) * nbnd + i];
        if (fabs(w) > 1e-14) atomicAdd(&fock_b[b], w * v);
        mexx[base + (long long)i * nbnd + i] = make_double2(-v, 0.0);
    } else {
        double2 a = mexx[base + (long long)j * nbnd + i];
        double2 c = mexx[base + (long long)i * nbnd + j];
        double re = -0.5 * (a.x + c.x);
        double im = -0.5 * (a.y - c.y);
        mexx[base + (long long)j * nbnd + i] = make_double2(re, im);
        mexx[base + (long long)i * nbnd + j] = make_double2(re, -im);
    }
}

// Compute ACE exchange energy fock1[b] = -sum_{k, i} wg[b, k, i] * ||Xi_{b,k}^H psi_{b,k,i}||^2
__global__ void k_batched_ace_energy_from_proj(
    int B, int nks, int nbnd,
    const int* __restrict__ active_b,
    const double* __restrict__ wg_all,     // [B * nks * nbnd]
    const double2* __restrict__ proj,      // [B * nks * nbnd * nbnd] = Xi^H @ evc
    double* __restrict__ fock_b            // [B] (zeroed before)
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * nks * nbnd * nbnd;
    if (tid >= total) return;

    int r = (int)(tid % nbnd);
    long long rem = tid / nbnd;
    int ib = (int)(rem % nbnd);
    rem /= nbnd;
    int k = (int)(rem % nks);
    int b = (int)(rem / nks);
    if (!active_b[b]) return;

    double w = wg_all[((long long)b * nks + k) * nbnd + ib];
    if (fabs(w) <= 1e-14) return;
    double2 v = proj[tid];
    atomicAdd(&fock_b[b], -w * (v.x * v.x + v.y * v.y));
}

// Gather active chunk's ACE Xi[chunk_b[c], chunk_k[c]] into contiguous xi_c[C, nbnd, kdim]
__global__ void k_batched_gather_ace_chunk(
    int C, int nbnd, int kdim, int nks,
    const int* __restrict__ chunk_b,
    const int* __restrict__ chunk_k,
    const int* __restrict__ exx_started_b,
    const double2* __restrict__ xi_all,    // [B * nks * nbnd * kdim]
    double2* __restrict__ xi_c             // [C * nbnd * kdim]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)C * nbnd * kdim;
    if (tid >= total) return;

    int pos = (int)(tid % (nbnd * kdim));
    int c = (int)(tid / (nbnd * kdim));
    int b = chunk_b[c];
    if (!exx_started_b[b]) {
        xi_c[tid] = make_double2(0.0, 0.0);
        return;
    }
    int k = chunk_k[c];
    xi_c[tid] = xi_all[(long long)(b * nks + k) * nbnd * kdim + pos];
}

}  // namespace vyv_batch
