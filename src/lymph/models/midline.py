"""Module for modeling metastatic progression bilaterally with tumor lateralization."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from lymph import diagnosis_times, matrix, modalities, models, types, utils

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
logger = logging.getLogger(__name__)


EXT_COL_OLD = ("tumor", "1", "extension")
CENT_COL_OLD = ("tumor", "1", "central")
EXT_COL_NEW = ("tumor", "core", "extension")
CENT_COL_NEW = ("tumor", "core", "central")
MAP_EXT_COL = ("_model", "core", "extension")
MAP_CENT_COL = ("_model", "core", "central")
MAP_T_COL = ("_model", "core", "t_stage")
MAP_COHORT_COL = ("_model", "core", "cohort")
EXT_DIST_COL = ("tumor", "algo", "extension_dist")
COHORT_COL = ("tumor", "algo", "cohort")


def parse_cohorts(
    cohorts: types.CohortsType | None,
) -> tuple[bool, ...]:
    """Turn the ``cohorts`` argument into a tuple of midline extension statuses.

    The position in the returned tuple is the cohort id. Cohorts are ordered from
    most lateralised to most extended: cohort 0 is the lateralised reference, and
    all lateralised cohorts come before all extended ones.

    >>> parse_cohorts(None)
    (False, True)
    >>> parse_cohorts({1: True, 0: False, 2: True})
    (False, True, True)
    >>> parse_cohorts([False, False, True])
    (False, False, True)
    """
    if cohorts is None:
        return (False, True)  # backwards compatible: one noext, one ext cohort

    if isinstance(cohorts, Mapping):
        ids = list(cohorts.keys())
        if sorted(ids) != list(range(len(ids))):
            raise ValueError(
                f"Cohort ids must be 0, 1, ..., N-1 without gaps, got {ids}.",
            )
        cohorts = [cohorts[cid] for cid in range(len(ids))]

    statuses = tuple(cohorts)
    if not all(isinstance(s, bool | np.bool_) for s in statuses):
        raise TypeError(f"Cohort statuses must be bools, got {statuses}.")

    statuses = tuple(bool(s) for s in statuses)
    # sorted() puts all False before all True; the set check ensures both exist
    if list(statuses) != sorted(statuses) or set(statuses) != {False, True}:
        raise ValueError(
            "Cohorts must be ordered with all lateralised (False) cohorts before "
            f"all extended (True) ones, and contain at least one of each: {statuses}.",
        )

    return statuses


class Midline(
    diagnosis_times.Composite,
    modalities.Composite,
    types.Model,
):
    r"""Models metastatic progression bilaterally with tumor lateralization.

    Model a bilateral lymphatic system where an additional risk factor can
    be provided in the data: Whether or not the primary tumor extended over the
    mid-sagittal line, or is located on the mid-sagittal line. Additionally, also
    how far the tumor is located from or how far it extends across the midline
    can be considered as a risk factor.

    It is reasonable to assume (and supported by data) that an extension of the primary
    tumor significantly increases the risk for metastatic spread to the contralateral
    side of the neck. This class attempts to capture this using a simple
    assumption: We assume that the probability of spread to the contralateral
    side for patients *with* midline extension is larger than for patients
    *without* it, but smaller than the probability of spread to the ipsilateral
    side. Formally:

    .. math::
        b_c^{\in} = \alpha \cdot b_i + (1 - \alpha) \cdot b_c^{\not\in}

    where :math:`b_c^{\in}` is the probability of spread from the primary tumor
    to the contralateral side for patients with midline extension, and
    :math:`b_c^{\not\in}` for patients without. :math:`\alpha` is the linear
    mixing parameter.

    Further, the more the tumor extends over the midline the higher the probability of
    spread to the contralateral side is expected to be. This model also enables
    incorporating extension distance in the form of distance cohorts. Each cohort
    (except for the reference cohort 0) then receives its own mixing parameter
    :math:`\alpha` and with that also its individual contralateral spread parameters:

    .. math::
        b_c^{j} = \alpha_j \cdot b_i + (1 - \alpha_j) \cdot b_c^{0},
        \quad j = 1, \dots, N - 1

    """

    def __init__(
        self,
        graph_dict: types.GraphDictType,
        is_symmetric: dict[str, bool] | None = None,
        use_mixing: bool = True,
        cohorts: types.CohortsType | None = None,
        use_central: bool = False,
        use_midext_evo: bool = True,
        named_params: Sequence[str] | None = None,
        marginalize_unknown: bool = True,
        uni_kwargs: dict[str, Any] | None = None,
        **_kwargs,
    ):
        """Initialize the model.

        The class is constructed in a similar fashion to the :py:class:`~.Bilateral`:
        That class contains one :py:class:`~.Unilateral` for each side of the neck,
        while this class contains several instances of :py:class:`~.Bilateral`:
        one per cohort (by default two: no midline extension and midline
        extension), and possibly one for central tumors and one or more for
        patients with unknown extension or cohort.

        Added keyword arguments in this constructor are ``use_mixing``, which controls
        whether to use the above described mixture of spread parameters from tumor to
        the LNLs. And ``use_central``, which controls whether to use a third
        :py:class:`~.Bilateral` model for the case of a central tumor location.

        The parameter ``cohorts`` defines the midline extension status of each cohort,
        see :py:data:`~lymph.types.CohortsType`. By default there are two cohorts:
        one without and one with midline extension.

        The parameter ``use_midext_evo`` decides whether the tumor's midline extensions
        should be considered a random variable, in which case it is evolved like the
        state of the LNLs, or not.

        With ``marginalize_unknown`` (default: ``True``), the model will also load
        patients with unknown midline extension status into the model and marginalize
        over their state of midline extension when computing the likelihood. This extra
        data is stored in a :py:class:`~.Bilateral` instance accessible via the
        attribute ``"unknown"``. Note that this bilateral instance does not get updated
        parameters or any other kind of attention. It is solely used to store the data
        and generate diagnosis matrices for those data.

        The ``uni_kwargs`` are passed to all bilateral models.

        .. seealso::

            :py:class:`Bilateral`: Several of these are held as attributes by this
            class. One for the case of a mid-sagittal extension of the primary
            tumor, one for the case of no such extension, (possibly) one for the case of
            a central/symmetric tumor, and (possibly) one for the case of unknown
            midline extension status. When using the cohorts functionality, there will
            be one instance per distance cohort and possibly two for the case of unknown
            cohort assignment but known extension status (one extended, one
            lateralised).
        """
        is_symmetric = dict(is_symmetric or {})
        is_symmetric.setdefault("tumor_spread", False)
        is_symmetric.setdefault("lnl_spread", True)

        if is_symmetric["tumor_spread"]:
            raise ValueError(
                "If you want the tumor spread to be symmetric, consider using the "
                "Bilateral class.",
            )
        self.is_symmetric = is_symmetric

        self.use_midext_evo = use_midext_evo
        if self.use_midext_evo and use_central:
            raise ValueError(
                "Evolution to central tumor not yet implemented. Choose to use either "
                "the central model or the midline extension evolution.",
                # Actually, this shouldn't be too hard, but we still need to think
                # about it for a bit.
            )

        # Initialize unified cohort model storage
        self._cohort_midext = parse_cohorts(cohorts)  # list of extension status
        self._cohort_models = [
            models.Bilateral(
                graph_dict=graph_dict,
                uni_kwargs=uni_kwargs,
                is_symmetric=self.is_symmetric,
            )
            for _ in self._cohort_midext
        ]

        # Build children dict for composite classes
        children = {
            f"cohort{cid}": model for cid, model in enumerate(self._cohort_models)
        }

        other_children = {}
        if use_central:
            self._central = models.Bilateral(
                graph_dict=graph_dict,
                uni_kwargs=uni_kwargs,
                is_symmetric={
                    "tumor_spread": True,
                    "lnl_spread": self.is_symmetric["lnl_spread"],
                },
            )
            other_children["central"] = self.central

        self._unknown_cohort: dict[bool, models.Bilateral] = {}
        if marginalize_unknown:
            self._unknown = models.Bilateral(
                graph_dict=graph_dict,
                uni_kwargs=uni_kwargs,
                is_symmetric=self.is_symmetric,
            )
            other_children["unknown"] = self.unknown

            for midext, cids in [
                (False, self.lateral_cohorts),
                (True, self.ext_cohorts),
            ]:
                if len(cids) > 1:
                    self._unknown_cohort[midext] = models.Bilateral(
                        graph_dict=graph_dict,
                        uni_kwargs=uni_kwargs,
                        is_symmetric=self.is_symmetric,
                    )
                    key = "unknown_cohort_ext" if midext else "unknown_cohort_noext"
                    other_children[key] = self._unknown_cohort[midext]
        else:
            self._discarded = models.Bilateral(
                graph_dict=graph_dict,
                uni_kwargs=uni_kwargs,
                is_symmetric=self.is_symmetric,
            )
            other_children["discarded"] = self._discarded

        diagnosis_times.Composite.__init__(
            self,
            distribution_children={
                **children,
                **other_children,
            },
            is_distribution_leaf=False,
        )
        modalities.Composite.__init__(
            self,
            modality_children={**children, **other_children},
            is_modality_leaf=False,
        )

        if use_mixing:
            self.mixing_params = 1 / self.num_cohorts

        self.midext_probs = 1 / self.num_cohorts

        if named_params is not None:
            self.named_params = named_params

        self._loaded: dict[str, tuple[models.Bilateral, np.ndarray]] = {}

    @classmethod
    def binary(cls, *args, **kwargs) -> Midline:
        """Create a binary model."""
        uni_kwargs = kwargs.pop("uni_kwargs", {})
        uni_kwargs["allowed_states"] = [0, 1]
        return cls(*args, uni_kwargs=uni_kwargs, **kwargs)

    @classmethod
    def trinary(cls, *args, **kwargs) -> Midline:
        """Create a trinary model."""
        uni_kwargs = kwargs.pop("uni_kwargs", {})
        uni_kwargs["allowed_states"] = [0, 1, 2]
        return cls(*args, uni_kwargs=uni_kwargs, **kwargs)

    @property
    def is_trinary(self) -> bool:
        """Return whether the model is trinary."""
        children = [model for model, _ in self._data_targets().values()]
        if self.use_central:
            children.append(self.central)

        statuses = {child.is_trinary for child in children}
        if len(statuses) > 1:
            raise ValueError("The bilateral models must have the same trinary status.")
        return statuses.pop()

    @property
    def noext(self) -> models.Bilateral:
        """The reference lateralised cohort model."""
        return self._cohort_models[0]

    @property
    def ext(self) -> models.Bilateral:
        """The extended cohort model. Only defined if there is exactly one."""
        if len(self.ext_cohorts) != 1:
            raise AttributeError(
                "`ext` is ambiguous with more than one extended cohort.",
            )
        return self._cohort_models[self.ext_cohorts[0]]

    @property
    def midext_prob(self) -> float:
        """Return the probability of midline extension (for one mixed cohort)."""
        if self.num_cohorts != 2:
            raise AttributeError(
                "`midext_prob` is ambiguous with more than two cohorts; "
                "use `midext_probs` instead.",
            )
        return self._midext_probs[1]

    @midext_prob.setter
    def midext_prob(self, value: float) -> None:
        """Set the probability of midline extension (only for one mixed cohort)."""
        if self.num_cohorts != 2:
            raise AttributeError(
                "`midext_prob` is ambiguous with more than two cohorts; "
                "use `midext_probs` instead.",
            )
        self.midext_probs = {1: value}

    @property
    def midext_probs(self) -> dict[int, float]:
        """Return the probabilities of midline extension.

        Without midline evolution this denotes the probability of belonging to each
        cohort. With midline evolution, this denotes the probability of the tumor
        growing from one cohort to the next one within a timestep.
        """
        return self._midext_probs.copy()

    def _validate_midext_probs(self, value: dict[int, float]) -> None:
        """Raise a ``ValueError`` if ``value`` is not valid for midext probs."""
        if set(value) != set(self.mixed_cohorts):
            raise ValueError(
                f"Midext probs needed exactly for cohorts {list(self.mixed_cohorts)}, "
                f"got {sorted(value)}.",
            )
        if not all(0.0 <= v <= 1.0 for v in value.values()):
            raise ValueError(
                "All midline extension probs must be in the range [0, 1].",
            )
        if not self.use_midext_evo and sum(value.values()) > 1.0:
            raise ValueError(
                f"The sum of midline extension probs cannot exceed 1.0, (got {value}).",
            )

    @midext_probs.setter
    def midext_probs(self, value: float | Mapping[int, float]) -> None:
        """Set the probability of midline extension or cohort membership.

        Without midline evolution this denotes the probability of belonging to each
        cohort. With midline evolution, this denotes the probability of the tumor
        growing from one cohort to the next one within a timestep.
        A single number sets all cohorts to that value. A mapping only updates the given
        cohorts and keeps the others, so individual values can be set.
        """
        if isinstance(value, Mapping):
            new_probs = {**self._midext_probs, **value}
        else:
            new_probs = dict.fromkeys(self.mixed_cohorts, float(value))

        self._validate_midext_probs(new_probs)
        self._midext_probs = new_probs

    @property
    def mixing_param(self) -> float | None:
        """Return the mixing parameter (only for one mixed cohort)."""
        if not self.use_mixing:
            return None
        if self.num_cohorts != 2:
            raise AttributeError(
                "`mixing_param` is ambiguous with more than two cohorts; "
                "use `mixing_params` instead.",
            )
        return self._mixing_params[1]

    @mixing_param.setter
    def mixing_param(self, value: float) -> None:
        """Set the mixing parameter (only for one mixed cohort)."""
        if self.num_cohorts != 2:
            raise AttributeError(
                "`mixing_param` is ambiguous with more than two cohorts, "
                "use `mixing_params` instead.",
            )
        self.mixing_params = {1: value}

    @property
    def mixing_params(self) -> dict[int, float]:
        """Return the mixing parameter of each cohort."""
        if hasattr(self, "_mixing_params"):
            return self._mixing_params.copy()
        return {}

    def _validate_mixing_params(self, value: dict[int, float]) -> None:
        """Raise a ``ValueError`` if ``value`` is not valid for mixing params."""
        if set(value) != set(self.mixed_cohorts):
            raise ValueError(
                f"Mixing params needed exactly for cohorts {list(self.mixed_cohorts)}, "
                f"got {sorted(value)}.",
            )
        if not all(0.0 <= v <= 1.0 for v in value.values()):
            raise ValueError("The mixing parameters must be in the range [0, 1].")

    @mixing_params.setter
    def mixing_params(self, value: float | Mapping[int, float]) -> None:
        """Set the mixing parameters.

        A single number sets all cohorts to that value. A mapping only updates the given
        cohorts and keeps the others, so individual values can be set.
        """
        if isinstance(value, Mapping):
            new_params = {**self._mixing_params, **value}
        else:
            new_params = dict.fromkeys(self.mixed_cohorts, float(value))
        self._validate_mixing_params(new_params)
        self._mixing_params = new_params

    @property
    def use_mixing(self) -> bool:
        """Return whether the model uses a mixing parameter."""
        return hasattr(self, "_mixing_params")

    @property
    def use_central(self) -> bool:
        """Return whether the model uses a central model."""
        return hasattr(self, "_central")

    @property
    def central(self) -> models.Bilateral:
        """Return the central model."""
        if self.use_central:
            return self._central
        raise AttributeError("This instance does not account for central tumors.")

    @property
    def marginalize_unknown(self) -> bool:
        """Return whether the model marginalizes over unknown midline extension.

        If cohort functionality is used, it will also marginalise over unknown
        cohort status. Patients whose extension status is known but whose cohort is
        not are marginalised over the cohorts with that extension status.
        """
        return hasattr(self, "_unknown")

    @property
    def unknown(self) -> models.Bilateral:
        """Return the model storing the patients with unknown midline extension."""
        if self.marginalize_unknown:
            return self._unknown
        raise AttributeError(
            "This instance does not marginalize over unknown midline extension.",
        )

    @property
    def num_cohorts(self) -> int:
        """Number of cohorts."""
        return len(self._cohort_midext)

    @property
    def cohorts(self) -> range:
        """All cohort ids, from most lateralised to most extended."""
        return range(self.num_cohorts)

    @property
    def mixed_cohorts(self) -> range:
        """Cohorts whose params are derived from the reference cohort 0."""
        return range(1, self.num_cohorts)

    @property
    def lateral_cohorts(self) -> list[int]:
        """Lateralised cohorts."""
        return [cid for cid, ext in enumerate(self._cohort_midext) if not ext]

    @property
    def ext_cohorts(self) -> list[int]:
        """Extended cohorts."""
        return [cid for cid, ext in enumerate(self._cohort_midext) if ext]

    def _mixing_key(self, cid: int) -> str:
        """Name of the mixing parameter of cohort ``cid``."""
        return "mixing" if self.num_cohorts == 2 else f"mixing{cid}"

    def _midext_key(self, cid: int) -> str:
        """Name of the midline extension probability of cohort ``cid``."""
        return "midext_prob" if self.num_cohorts == 2 else f"midext_prob{cid}"

    def _cohort_prefix(self, cid: int) -> str:
        """Prefix of the contra tumor spread of cohort ``cid`` without mixing."""
        if self.num_cohorts == 2:
            return "ext" if cid == 1 else "noext"
        return f"cohort{cid}"

    def _data_targets(self) -> dict[str, tuple[models.Bilateral, list[int]]]:
        """Return the child models that receive patient data.

        A dict with a label for each child model, the model itself and the
        corresponding cohorts is returned.
        """
        targets = {
            f"cohort{cid}": (m, [cid]) for cid, m in enumerate(self._cohort_models)
        }
        if self.marginalize_unknown:
            targets["unknown"] = (self.unknown, list(self.cohorts))
            for status, model in self._unknown_cohort.items():
                cids = self.ext_cohorts if status else self.lateral_cohorts
                key = "unknown_cohort_ext" if status else "unknown_cohort_noext"
                targets[key] = (model, cids)
        return targets

    @property
    def patient_data(self) -> pd.DataFrame:
        """Dataset with an additional column denoting corresponding models.

        Contains every loaded patient, in the order of the input data. The index is
        the patient's row position in the input data, and the column
        ``("_model", "core", "cohort")`` names the child model it was assigned to
        (``"discarded"`` if it is not modelled).
        """
        if not self._loaded:
            raise AttributeError("No patient data loaded yet.")
        frames = []
        for name, (model, rows) in self._loaded.items():
            frame = model.patient_data.copy()
            frame.index = rows
            frame[MAP_COHORT_COL] = name  # e.g. ("_model", "core", "cohort")
            frames.append(frame)
        return pd.concat(frames).sort_index()

    def get_tumor_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> dict[str, float] | Iterable[float]:
        """Return the tumor spread parameters of the model.

        If the model uses the mixing parameter, the returned params will contain the
        ipsilateral spread from tumor to LNLs, the contralateral ones for the case of
        no midline extension (or the reference cohort 0), and the mixing parameters.
        Otherwise, it will contain the contralateral params for the cases of present
        and absent midline extension (or the various distance cohorts).
        """
        params = {}
        params["ipsi"] = self._cohort_models[0].ipsi.get_tumor_spread_params(
            as_flat=as_flat,
        )

        if self.use_mixing:
            params["contra"] = self._cohort_models[0].contra.get_tumor_spread_params(
                as_flat=as_flat,
            )
            mixing_params = self.mixing_params
            for cid in self.mixed_cohorts:
                params[self._mixing_key(cid)] = mixing_params[cid]

        else:
            for cid, model in enumerate(self._cohort_models):
                params[self._cohort_prefix(cid)] = {
                    "contra": model.contra.get_tumor_spread_params(as_flat=as_flat),
                }

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def get_lnl_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> dict[str, float] | Iterable[float]:
        """Return the LNL spread parameters of the model.

        Depending on the value of ``is_symmetric["lnl_spread"]``, the returned params
        may contain only one set of spread parameters (if ``True``) or one for the ipsi-
        and one for the contralateral side (if ``False``).
        """
        lnl_params = self._cohort_models[0].get_lnl_spread_params(as_flat=False)

        if not all(
            self._cohort_models[cid].get_lnl_spread_params(as_flat=False) == lnl_params
            for cid in self.mixed_cohorts
        ):
            warnings.warn(
                "LNL spread params not synched between ext and noext or cohort models. "
                "Returning the noext / reference model params.",
            )

        if self.use_central:
            central_lnl_params = self.central.get_lnl_spread_params(as_flat=False)
            if central_lnl_params != lnl_params:
                warnings.warn(
                    "LNL spread params not synched between central and noext models. "
                    "Returning the noext / reference params.",
                )

        if as_flat or not as_dict:
            lnl_params = utils.flatten(lnl_params)

        return lnl_params if as_dict else lnl_params.values()

    def get_spread_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> dict[str, float] | Iterable[float]:
        """Return the spread parameters of the model.

        This combines the returned values from the calls to
        :py:meth:`get_tumor_spread_params` and :py:meth:`get_lnl_spread_params`.
        """
        params = self.get_tumor_spread_params(as_flat=False)
        lnl_spread_params = self.get_lnl_spread_params(as_flat=False)

        if self.is_symmetric["lnl_spread"]:
            params.update(lnl_spread_params)
        else:
            if "contra" not in params:
                params["contra"] = {}
            params["ipsi"].update(lnl_spread_params["ipsi"])
            params["contra"].update(lnl_spread_params["contra"])

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def get_params(
        self,
        as_dict: bool = True,
        as_flat: bool = True,
    ) -> types.ParamsType:
        """Return all the parameters of the model.

        Includes the spread parameters from the call to :py:meth:`get_spread_params`
        and the distribution parameters from the call to
        :py:meth:`~.diagnosis_times.Composite.get_distribution_params`. It also appends
        the probability of midline extension / cohort membership to the end of the
        returned params.
        """
        params = {}
        params.update(self.get_spread_params(as_flat=as_flat))
        params.update(self.get_distribution_params(as_flat=as_flat))

        midext_probs = self.midext_probs
        for cid in self.mixed_cohorts:
            params[self._midext_key(cid)] = midext_probs[cid]

        if as_flat or not as_dict:
            params = utils.flatten(params)

        return params if as_dict else params.values()

    def set_tumor_spread_params(
        self,
        *args: float,
        **kwargs: float,
    ) -> types.ParamsType:
        """Set the spread parameters of the midline model.

        In analogy to the :py:meth:`get_tumor_spread_params` method, this method sets
        the parameters describing how the tumor spreads to the LNLs. How many params
        to provide to this model depends on the value of the ``use_mixing`` and the
        ``use_central`` attributes. Have a look at what the
        :py:meth:`get_tumor_spread_params` method returns for an insight in what you
        can provide.
        """
        cohort_keys = [self._cohort_prefix(cid) for cid in self.cohorts]
        expected_keys = ["ipsi", "contra"] + cohort_keys

        kwargs, global_kwargs = utils.unflatten_and_split(
            kwargs,
            expected_keys=expected_keys,
        )

        # Set ipsilateral tumor spread for all models (same for all)
        ipsi_kwargs = global_kwargs.copy()
        ipsi_kwargs.update(kwargs.get("ipsi", {}))
        if self.use_central:
            self.central.set_tumor_spread_params(*args, **ipsi_kwargs)

        for cid in self.mixed_cohorts:
            self._cohort_models[cid].ipsi.set_tumor_spread_params(*args, **ipsi_kwargs)
        args = self._cohort_models[0].ipsi.set_tumor_spread_params(*args, **ipsi_kwargs)

        # Set contralateral tumor spread
        if self.use_mixing:
            contra_kwargs = global_kwargs.copy()
            contra_kwargs.update(kwargs.get("contra", {}))
            args = self._cohort_models[0].contra.set_tumor_spread_params(
                *args,
                **contra_kwargs,
            )

            new_mixing = {}
            for cid in self.mixed_cohorts:
                value, args = utils.popfirst(args)
                value = global_kwargs.get(self._mixing_key(cid), value)
                if value is not None:
                    new_mixing[cid] = value
            if new_mixing:
                self.mixing_params = new_mixing

            ipsi = self._cohort_models[0].ipsi.get_tumor_spread_params()
            contra = self._cohort_models[0].contra.get_tumor_spread_params()
            for cid, alpha in self.mixing_params.items():
                mixed = {
                    key: alpha * ipsi[key] + (1 - alpha) * contra[key] for key in ipsi
                }
                self._cohort_models[cid].contra.set_tumor_spread_params(
                    **mixed,
                )

        else:
            for cid, model in enumerate(self._cohort_models):
                cohort_kwargs, _ = utils.unflatten_and_split(
                    kwargs.get(self._cohort_prefix(cid), {}),
                    expected_keys=["contra"],
                )
                contra_kwargs = global_kwargs.copy()
                contra_kwargs.update(cohort_kwargs.get("contra", {}))
                args = model.contra.set_tumor_spread_params(
                    *args,
                    **contra_kwargs,
                )

        return args

    def set_lnl_spread_params(self, *args: float, **kwargs: float) -> Iterable[float]:
        """Set the LNL spread parameters of the midline model.

        This works exactly like the :py:meth:`.Bilateral.set_lnl_spread_params` for the
        user, but under the hood, the parameters also need to be distributed to all
        instances of :py:class:`~.Bilateral` depending on the value of the
        ``use_central`` attribute.
        """
        cohort_keys = [self._cohort_prefix(cid) for cid in self.cohorts]
        expected_keys = ["ipsi", "contra"] + cohort_keys

        kwargs, global_kwargs = utils.unflatten_and_split(
            kwargs,
            expected_keys=expected_keys,
        )

        ipsi_kwargs = global_kwargs.copy()
        ipsi_kwargs.update(kwargs.get("ipsi", {}))

        if self.is_symmetric["lnl_spread"]:
            # For symmetric lnl spread, use the same params for all sides of all models
            if self.use_central:
                self.central.ipsi.set_lnl_spread_params(*args, **global_kwargs)
                self.central.contra.set_lnl_spread_params(*args, **global_kwargs)

            # Apply to all models
            for cid in self.mixed_cohorts:
                self._cohort_models[cid].ipsi.set_lnl_spread_params(
                    *args,
                    **global_kwargs,
                )
                self._cohort_models[cid].contra.set_lnl_spread_params(
                    *args,
                    **global_kwargs,
                )
            self._cohort_models[0].ipsi.set_lnl_spread_params(*args, **global_kwargs)
            args = self._cohort_models[0].contra.set_lnl_spread_params(
                *args,
                **global_kwargs,
            )

        else:
            # For asymmetric lnl spread, use different params for ipsi and contra
            if self.use_central:
                self.central.ipsi.set_lnl_spread_params(*args, **ipsi_kwargs)

            # Apply ipsilateral params to all models
            for cid in self.mixed_cohorts:
                self._cohort_models[cid].ipsi.set_lnl_spread_params(
                    *args,
                    **ipsi_kwargs,
                )
            args = self._cohort_models[0].ipsi.set_lnl_spread_params(
                *args,
                **ipsi_kwargs,
            )

            # Apply contralateral params to all models based on midext status
            contra_kwargs = global_kwargs.copy()
            contra_kwargs.update(kwargs.get("contra", {}))
            if self.use_central:
                self.central.contra.set_lnl_spread_params(*args, **contra_kwargs)

            for cid in self.mixed_cohorts:
                self._cohort_models[cid].contra.set_lnl_spread_params(
                    *args,
                    **contra_kwargs,
                )
            args = self._cohort_models[0].contra.set_lnl_spread_params(
                *args,
                **contra_kwargs,
            )

        return args

    def set_spread_params(self, *args: float, **kwargs: float) -> Iterable[float]:
        """Set the spread parameters of the midline model."""
        args = self.set_tumor_spread_params(*args, **kwargs)
        return self.set_lnl_spread_params(*args, **kwargs)

    def set_params(
        self,
        *args: float,
        **kwargs: float,
    ) -> Iterable[float]:
        """Set all parameters of the model.

        Combines the calls to :py:meth:`.set_spread_params` and
        :py:meth:`.set_distribution_params`. Additionally, it sets the probabilities
        for midline extension. Note that these parameters are always the last ones that
        are set after the spread and distribution parameters.
        """
        # take the midext probs out of kwargs, so they aren't passed to the children
        midext_kwargs = {
            cid: kwargs.pop(self._midext_key(cid))
            for cid in self.mixed_cohorts
            if self._midext_key(cid) in kwargs
        }

        args = self.set_spread_params(*args, **kwargs)
        args = self.set_distribution_params(*args, **kwargs)

        new_midext_probs = {}
        for cid in self.mixed_cohorts:
            value, args = utils.popfirst(args)
            if value is not None:
                new_midext_probs[cid] = value
        new_midext_probs.update(midext_kwargs)  # names override positions

        if new_midext_probs:
            self.midext_probs = new_midext_probs

        return args

    def _route_patients(
        self,
        patient_data: pd.DataFrame,
        cohort_bins: Sequence[float] | None,
    ) -> pd.Series:
        """Return for each patient the name of the child model it is loaded into."""
        midext = utils.get_item(patient_data, [EXT_COL_NEW, EXT_COL_OLD])
        cohort = pd.Series(np.nan, index=patient_data.index)

        if COHORT_COL in patient_data.columns:
            given = patient_data[COHORT_COL]
            invalid = given.notna() & ~given.isin(self.cohorts)
            if invalid.any():
                raise ValueError(
                    f"Column {COHORT_COL} must contain one "
                    f"of {list(self.cohorts)} or NaN.",
                )
            cohort = given.astype(float)

        if cohort_bins is not None:
            if EXT_DIST_COL not in patient_data.columns:
                raise ValueError(
                    f"`cohort_bins` given, but column {EXT_DIST_COL} is missing.",
                )
            if len(cohort_bins) - 1 != self.num_cohorts:
                raise ValueError(
                    f"{len(cohort_bins) - 1} bins for {self.num_cohorts} cohorts.",
                )
            binned = pd.cut(
                patient_data[EXT_DIST_COL],
                bins=cohort_bins,
                labels=list(self.cohorts),
                include_lowest=True,
            ).astype(float)

            cohort = cohort.fillna(binned)

        elif self.num_cohorts > 2 and COHORT_COL not in patient_data.columns:
            raise ValueError(
                f"With more than two cohorts, `cohort_bins` or column {COHORT_COL} "
                "is required.",
            )

        route = pd.Series("unknown", index=patient_data.index)  # extension unknown
        known = cohort.notna()
        route[known] = "cohort" + cohort[known].astype(int).astype(str)

        # extension known, but cohort not (distance or cohort column entry missing)
        for status, cids in [(False, self.lateral_cohorts), (True, self.ext_cohorts)]:
            no_cohort = ~known & (midext == status)
            if len(cids) == 1:
                route[no_cohort] = f"cohort{cids[0]}"
            else:
                route[no_cohort] = f"unknown_cohort_{'ext' if status else 'noext'}"

        if self.use_central:
            is_central = (  # noqa: E712
                utils.get_item(patient_data, [CENT_COL_NEW, CENT_COL_OLD])
            ) == True
            route[is_central] = "central"

        return route

    def load_patient_data(
        self,
        patient_data: pd.DataFrame,
        mapping: callable = utils.early_late_mapping,
        cohort_bins: Sequence[float] | None = None,
    ) -> None:
        """Load patient data into the model.

        Each patient is assigned to exactly one child model, using the first rule
        that applies:

        1. Central tumor (``("tumor", "core", "central")`` is ``True``) and
           :py:attr:`.use_central` is set: the :py:attr:`.central` model.
        2. Cohort given in ``("tumor", "algo", "cohort")``: that cohort's model.
        3. ``cohort_bins`` given and the distance in
           ``("tumor", "algo", "extension_dist")`` reported: the cohort of the bin
           it falls into. ``cohort_bins`` are the bin edges, one more than there
           are cohorts. The lowest edge is included.
        4. Only the extension status (``("tumor", "core", "extension")``) known:
           the cohort with that status if there is only one, otherwise an
           unknown-cohort model that marginalizes over the cohorts with that status.
        5. Nothing known: the :py:attr:`.unknown` model, which marginalizes over all
           cohorts.

        Unknown-cohort and unknown patients are only kept for modelling if
        :py:attr:`.marginalize_unknown` is ``True``. Otherwise they are labelled as
        discarded with a warning. The columns are not checked for consistency with
        each other.

        The split data is sent to the :py:meth:`.Bilateral.load_patient_data` method of
        the respective models.
        """
        route = self._route_patients(patient_data, cohort_bins)

        data_models = {name: model for name, (model, _) in self._data_targets().items()}
        if self.use_central:
            data_models["central"] = self.central

        route.mask(~route.isin(data_models), "discarded", inplace=True)
        if not self.marginalize_unknown:
            data_models["discarded"] = self._discarded
        self._loaded = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for name, model in data_models.items():
                selected = (route == name).to_numpy()
                model.load_patient_data(patient_data[selected], mapping)
                self._loaded[name] = (model, np.flatnonzero(selected))

        seen = set()
        for caught_warning in caught:
            message = str(caught_warning.message)
            if message.startswith("No data for T-stage"):
                continue
            if (caught_warning.category, message) not in seen:
                seen.add((caught_warning.category, message))
                warnings.warn(message, category=caught_warning.category, stacklevel=2)

        loaded_t_stages = set(self.patient_data[MAP_T_COL])
        for t_stage in self.t_stages:
            if t_stage not in loaded_t_stages:
                warnings.warn(
                    f"No data for T-stage {t_stage} found.",
                    category=types.DataWarning,
                    stacklevel=2,
                )

        discarded = route.eq("discarded")
        if discarded.any():
            warnings.warn(f"Discarding {discarded.sum()} patients with unknown cohort.")

    def midext_evo(self) -> np.ndarray:
        """Evolve only the state of the midline extension."""
        evo = self.midext_evo_cohorts()
        noext = evo[:, self.lateral_cohorts].sum(axis=1)
        return np.stack([noext, 1.0 - noext], axis=1)

    def midext_evo_cohorts(self) -> np.ndarray:
        """Evolve only the state of the cohorts.

        Returns an array of dimensions (max_time + 1, num_cohorts) denoting the
        probability for being in cohort c at time t.
        """
        if not self.use_midext_evo:
            raise ValueError(
                "Cohort evolution is only defined with `use_midext_evo=True`.",
            )
        p = self.midext_probs
        last = self.num_cohorts - 1
        evo = np.zeros(
            shape=(self.max_time + 1, self.num_cohorts),
            dtype=float,
        )
        evo[0, 0] = 1.0
        for t in range(self.max_time):
            evo[t + 1, 0] = (1.0 - p[1]) * evo[t, 0]
            for cid in self.mixed_cohorts:
                leave = p[cid + 1] if cid < last else 0.0
                evo[t + 1, cid] = p[cid] * evo[t, cid - 1] + (1.0 - leave) * evo[t, cid]
        return evo

    def contra_state_dist_evo(
        self,
        conditional: bool = False,
    ) -> dict[int, np.ndarray]:
        """Evolve the contralateral state distribution for each cohort.

        Returns a dict mapping each cohort id to an array of shape
        ``(max_time + 1, num_states)``. By default, the value at ``[t, i]`` is the
        joint probability of the contralateral side being in state ``i`` at time
        ``t`` **AND** the tumor belonging to that cohort at time ``t``.

        Without midline extension evolution, this is the cohort's own evolution
        weighted by its cohort probability. With evolution, a tumor in cohort ``c``
        at time ``t`` has passed through the cohorts ``0, ..., c - 1`` before, so
        the evolution is computed recursively from the previous cohort.

        If ``conditional=True``, return P(state | cohort) instead, i.e. the
        unweighted evolution of each cohort. This is only defined without midline
        extension evolution.
        """
        if conditional and self.use_midext_evo:
            raise NotImplementedError(
                "Unweighted (per-cohort) contra evolution is only defined "
                "without midline extension evolution.",
            )
        p = self.midext_probs

        if not self.use_midext_evo:
            evos = {
                cid: m.contra.state_dist_evo()
                for cid, m in enumerate(self._cohort_models)
            }
            if conditional:
                return evos
            weights = {0: 1.0 - sum(p.values()), **p}
            return {cid: weights[cid] * evo for cid, evo in evos.items()}

        last = self.num_cohorts - 1
        coh0_evo = self._cohort_models[0].contra.state_dist_evo()
        midext_evo_coh = self.midext_evo_cohorts()
        evo = {0: coh0_evo * midext_evo_coh[:, 0].reshape(-1, 1)}
        for cid in self.mixed_cohorts:
            leave = p[cid + 1] if cid < last else 0.0
            trans = self._cohort_models[cid].contra.transition_matrix()
            current = np.zeros_like(coh0_evo)
            for t in range(self.max_time):
                current[t + 1] = (
                    (p[cid] * evo[cid - 1][t]) + (1.0 - leave) * current[t]
                ) @ trans
            evo[cid] = current
        return evo

    def state_dist(
        self,
        t_stage: str = "early",
        mode: Literal["HMM", "BN"] = "HMM",
        central: bool = False,
    ) -> np.ndarray:
        """Compute the joint over ipsi- & contralateral hidden states and ext / cohorts.

        If ``central=False``, the result has shape (num_cohorts, num_states, num_states)
        where the first axis is the cohort (by default 0 = no extension, 1 = extension),
        the second for the ipsilateral state, and the third for the contralateral state.

        If ``central=True``, the result will be the state distribution of the central
        model's :py:meth:`.Bilateral.state_dist` method.
        """
        if central:
            return self.central.state_dist(t_stage, mode)
        ipsi_dist_evo = self._cohort_models[0].ipsi.state_dist_evo()

        contra_dist_evo = self.contra_state_dist_evo()

        if mode == "HMM":
            time_marg_matrix = np.diag(self.get_distribution(t_stage).pmf)
            return np.stack(
                [
                    ipsi_dist_evo.T @ time_marg_matrix @ contra_dist_evo[cid]
                    for cid in self.cohorts
                ],
            )

        raise NotImplementedError("Only HMM mode is supported as of now.")

    def obs_dist(
        self,
        given_state_dist: np.ndarray | None = None,
        t_stage: str = "early",
        mode: Literal["HMM", "BN"] = "HMM",
        central: bool = False,
    ) -> np.ndarray:
        """Compute the joint distribution over the ipsi- & contralateral observations.

        If ``given_state_dist`` is provided, ``t_stage``, ``mode``, and ``central`` are
        ignored. The provided state distribution may be 2D or 3D. The returned
        distribution will have the same dimensionality.

        .. seealso::

            :py:meth:`.Unilateral.obs_dist`
                The corresponding unilateral function. Note that this method returns
                a 2D array, because it computes the probability of any possible
                combination of ipsi- and contralateral observations.

        """
        if given_state_dist is None:
            given_state_dist = self.state_dist(
                t_stage=t_stage,
                mode=mode,
                central=central,
            )
        if given_state_dist.ndim == 2:
            return self._cohort_models[0].obs_dist(given_state_dist=given_state_dist)

        return np.stack(
            [
                model.obs_dist(given_state_dist=given_state_dist[cid])
                for cid, model in enumerate(self._cohort_models)
            ],
        )

    def patient_likelihoods(
        self,
        t_stage: str | None = None,
        mode: Literal["HMM", "BN"] = "HMM",
        per_cohort: bool = False,
    ) -> np.ndarray:
        """Compute the likelihood of each patient individually.

        It will return an array with the likelihood of each patient. Patients that
        are not modelled (only possible if :py:attr:`.marginalize_unknown` is
        ``False``, see :py:meth:`load_patient_data`) get NaN. Hence,
        ``np.nansum(np.log(model.patient_likelihoods(t_stage)))`` equals
        ``model.likelihood(t_stage=t_stage)``.

        If the option ``per_cohort`` is set to ``True``, the likelihood of the patient's
        diagnosis within each cohort is returned, conditioned on being assigned to that
        cohort. This is only defined without midline extension evolution, i.e. if
        ``use_midext_evo`` is ``False``. Central patients then get NaN in every column.

        Only patients of the given T-stage (argument ``t_stage``) are returned.
        """
        if mode != "HMM":
            raise NotImplementedError("Only HMM mode is supported as of now.")
        ipsi_dist_evo = self._cohort_models[0].ipsi.state_dist_evo()
        contra_dist_evo = self.contra_state_dist_evo(conditional=per_cohort)
        t_stages = self.t_stages if t_stage is None else [t_stage]

        patient_data = self.patient_data
        llhs = np.zeros((len(patient_data), self.num_cohorts))
        central_llhs = np.full(len(patient_data), np.nan)

        t_col = patient_data[MAP_T_COL].to_numpy()

        for stage in t_stages:
            diag_time_matrix = np.diag(self.get_distribution(stage).pmf)
            joint = {
                cid: ipsi_dist_evo.T @ diag_time_matrix @ contra_dist_evo[cid]
                for cid in self.cohorts
            }
            for name, (model, cids) in self._data_targets().items():
                _, rows = self._loaded[name]
                stage_rows = rows[t_col[rows] == stage]
                for cid in cids:
                    llhs[stage_rows, cid] = matrix.fast_trace(
                        model.ipsi.diagnosis_matrix(stage),
                        joint[cid] @ model.contra.diagnosis_matrix(stage).T,
                    )
            if self.use_central:
                _, rows = self._loaded["central"]
                stage_rows = rows[t_col[rows] == stage]
                central_llhs[stage_rows] = self.central.patient_likelihoods(stage)

        if not self.marginalize_unknown:
            rows = self._loaded["discarded"][1]
            llhs[rows] = np.nan
        is_central = ~np.isnan(central_llhs)
        if per_cohort:
            llhs[is_central] = np.nan
        else:
            llhs = llhs.sum(axis=1)
            llhs[is_central] = central_llhs[is_central]
        return llhs[np.isin(t_col, t_stages)]

    def _hmm_likelihood(
        self,
        log: bool = True,
        for_t_stage: str | None = None,
    ) -> float:
        """Compute the likelihood of the stored data under the hidden Markov model."""
        llh = 0.0 if log else 1.0

        ipsi_dist_evo = self._cohort_models[0].ipsi.state_dist_evo()
        contra_dist_evo = self.contra_state_dist_evo()

        t_stages = self.t_stages if for_t_stage is None else [for_t_stage]
        for stage in t_stages:
            diag_time_matrix = np.diag(self.get_distribution(stage).pmf)
            joint = {
                cid: ipsi_dist_evo.T @ diag_time_matrix @ contra_dist_evo[cid]
                for cid in self.cohorts
            }
            for model, cids in self._data_targets().values():
                state_dist = sum(joint[cid] for cid in cids)

                patient_llhs = matrix.fast_trace(
                    model.ipsi.diagnosis_matrix(stage),
                    state_dist @ model.contra.diagnosis_matrix(stage).T,
                )
                llh = utils.add_or_mult(llh, patient_llhs, log=log)

        if self.use_central:
            central_llh = self.central.likelihood(log=log, t_stage=for_t_stage)
            llh = llh + central_llh if log else llh * central_llh

        return llh

    def likelihood(
        self,
        given_params: types.ParamsType | None = None,
        log: bool = True,
        t_stage: str | None = None,
        mode: Literal["HMM", "BN"] = "HMM",
    ) -> float:
        """Compute the (log-)likelihood of the stored data given the model (and params).

        See the documentation of :py:meth:`.types.Model.likelihood` for more
        information on how to use the ``given_params`` parameter.

        Returns the log-likelihood if ``log`` is set to ``True``. Note that in contrast
        to the :py:class:`.Bilateral` model, the midline model does not support the
        Bayesian network mode.

        .. note::

            The computation is faster if no parameters are given, since then the
            transition matrix does not need to be recomputed.

        .. seealso::

            :py:meth:`.Unilateral.likelihood`
                The corresponding unilateral function.
        """
        try:
            # all functions and methods called here should raise a ValueError if the
            # given parameters are invalid...
            utils.safe_set_params(self, given_params)
        except ValueError:
            return -np.inf if log else 0.0

        if mode == "HMM":
            return self._hmm_likelihood(log, t_stage)

        raise NotImplementedError("Only HMM mode is supported as of now.")

    def _reduce_cohorts(
        self,
        state_dist: np.ndarray,
        midext: bool | None = None,
        cohort: int | None = None,
    ) -> np.ndarray:
        """Reduce a 3D ``state_dist`` (cohort, ipsi, contra) to 2D.

        With ``cohort``, select that cohort. Otherwise sum over the cohorts with the
        given ``midext`` status, or over all cohorts if ``midext`` is ``None``.
        """
        if cohort is not None:
            if isinstance(cohort, bool) or cohort not in self.cohorts:
                raise ValueError(
                    f"cohort must be one of {list(self.cohorts)}, got {cohort!r}",
                )
            if midext is not None and midext != self._cohort_midext[cohort]:
                raise ValueError(f"Inconsistent cohort {cohort} and midext {midext}.")
            return state_dist[cohort]

        if midext is not None:
            cids = self.ext_cohorts if midext else self.lateral_cohorts
            return state_dist[cids].sum(axis=0)

        return state_dist.sum(axis=0)

    def posterior_state_dist(
        self,
        given_params: types.ParamsType | None = None,
        given_state_dist: np.ndarray | None = None,
        given_diagnosis: dict[str, types.DiagnosisType] | None = None,
        t_stage: str = "early",
        mode: Literal["HMM", "BN"] = "HMM",
        midext: bool | None = None,
        central: bool = False,
        cohort: int | None = None,
    ) -> np.ndarray:
        """Compute the posterior state distribution.

        Using either the ``given_params`` or the ``given_state_dist`` argument, this
        method computes the posterior state distribution of the model for the
        ``given_diagnosis``, a specific ``t_stage``, whether the tumor extends over the
        mid-sagittal line (``midext``) or belongs to a distance cohort (``cohort``),
        and whether it is central (``central``, only used if :py:attr:`use_central`
        is ``True``).

        If both ``midext`` and ``cohort`` are given, they must be consistent.
        If only ``midext`` is given, we sum over the matching cohorts.

        .. seealso::

            :py:meth:`.types.Model.posterior_state_dist`
                The corresponding method in the base class.
            :py:meth:`.Bilateral.posterior_state_dist`
                The bilateral method that is ultimately called by this one.
        """
        # NOTE: When given a 2D state distribution, it does not matter which of the
        #       Bilateral models is used to compute the risk, since the state dist is
        #       is the only thing that could differ between models.
        if given_state_dist is None:
            utils.safe_set_params(self, given_params)
            given_state_dist = self.state_dist(
                t_stage=t_stage,
                mode=mode,
                central=central,
            )

        if given_state_dist.ndim == 2:
            return self._cohort_models[0].posterior_state_dist(
                given_state_dist=given_state_dist,
                given_diagnosis=given_diagnosis,
            )

        if central:
            raise ValueError(
                "The `given_state_dist` must be 2D for the central model.",
            )

        given_state_dist = self._reduce_cohorts(given_state_dist, midext, cohort)
        given_state_dist = given_state_dist / given_state_dist.sum()

        return self._cohort_models[0].posterior_state_dist(
            given_state_dist=given_state_dist,
            given_diagnosis=given_diagnosis,
        )

    def marginalize(
        self,
        involvement: dict[str, types.PatternType] | None = None,
        given_state_dist: np.ndarray | None = None,
        t_stage: str = "early",
        mode: Literal["HMM", "BN"] = "HMM",
        midext: bool | None = None,
        central: bool = False,
        cohort: int | None = None,
    ) -> float:
        """Marginalize ``given_state_dist`` over matching ``involvement`` patterns.

        Any state that matches the provided ``involvement`` pattern is marginalized
        over. For this, the :py:func:`.matrix.compute_encoding` function is used.

        The arguments ``t_stage``, ``mode``, and ``central`` are only used if
        ``given_state_dist`` is ``None``. In this case they are passed to the
        :py:meth:`.state_dist` method.

        The argument ``cohort`` allows selection of a specific cohort, while the
        argument ``midext`` will marginalize over lateralised or extended cohorts.
        """
        if involvement is None:
            involvement = {}

        if given_state_dist is None:
            given_state_dist = self.state_dist(
                t_stage=t_stage,
                mode=mode,
                central=central,
            )

        if given_state_dist.ndim == 2:
            return self._cohort_models[0].marginalize(
                involvement=involvement,
                given_state_dist=given_state_dist,
            )

        given_state_dist = self._reduce_cohorts(given_state_dist, midext, cohort)

        return self._cohort_models[0].marginalize(
            involvement=involvement,
            given_state_dist=given_state_dist,
        )

    def risk(
        self,
        involvement: types.PatternType | None = None,
        given_params: types.ParamsType | None = None,
        given_state_dist: np.ndarray | None = None,
        given_diagnosis: dict[str, types.DiagnosisType] | None = None,
        t_stage: str = "early",
        midext: bool | None = None,
        central: bool = False,
        mode: Literal["HMM", "BN"] = "HMM",
        cohort: int | None = None,
    ) -> float:
        """Compute the risk of nodal involvement ``given_diagnosis``.

        In addition to the arguments of the :py:meth:`.Bilateral.risk` method, this
        also allows specifying if the patient's tumor extended over the mid-sagittal
        line (``midext=True``) or if it belonged to a specific cohort (``cohort``)
        or if it was even located right on that line (``central=True``).

        For logical reasons, ``midext=False`` makes no sense if ``central=True`` and
        is thus ignored.

        .. warning::

            As in the :py:meth:`.Bilateral.posterior_state_dist` method, you may
            provide a precomputed (joint) state distribution in the ``given_state_dist``
            argument. Here, this ``given_state_dist`` may be a 2D array, in which case
            it is assumed you know how it was computed and the arguments ``t_stage``,
            ``midext``, ``central``, and ``mode`` are ignored. If it is 3D, it should
            have the shape ``(num_cohorts, num_states, num_states)`` and be the output
            of the :py:meth:`.Midline.state_dist` method. In this case, the ``midext``
            or ``cohort`` arguments are *not* ignored: ``cohort`` may be used
            to select the correct state distribution and ``midext`` sums over the
            cohorts of that status (when ``True`` or ``False``), or marginalizes over
            the midline extension status (when ``midext=None``).
        """
        posterior_state_dist = self.posterior_state_dist(
            given_params=given_params,
            given_state_dist=given_state_dist,
            given_diagnosis=given_diagnosis,
            t_stage=t_stage,
            midext=midext,
            central=central,
            mode=mode,
            cohort=cohort,
        )

        return self.marginalize(
            involvement=involvement,
            given_state_dist=posterior_state_dist,
            midext=midext,
            cohort=cohort,
        )

    def draw_patients(
        self,
        num: int,
        stage_dist: Iterable[float],
        rng: np.random.Generator | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Draw ``num`` patients from the parameterized model."""
        if rng is None:
            rng = np.random.default_rng(seed)

        if sum(stage_dist) != 1.0:
            warnings.warn("Sum of stage distribution is not 1. Renormalizing.")
            stage_dist = np.array(stage_dist) / sum(stage_dist)

        if self.use_central:
            raise NotImplementedError(
                "Drawing patients from the central model not yet supported.",
            )

        drawn_t_stages = rng.choice(
            a=self.t_stages,
            p=stage_dist,
            size=num,
        )
        distributions = self.get_all_distributions()
        drawn_diag_times = np.array(
            [
                distributions[t_stage].draw_diag_times(rng=rng)
                for t_stage in drawn_t_stages
            ],
        )

        if self.use_midext_evo:
            midext_evo = self.midext_evo_cohorts()
            drawn_cohorts = np.array(
                [rng.choice(a=self.cohorts, p=midext_evo[t]) for t in drawn_diag_times],
            )
        else:
            p = self.midext_probs
            drawn_cohorts = rng.choice(
                a=self.cohorts,
                p=[1.0 - sum(p.values()), *p.values()],
                size=num,
            )

        ipsi_evo = self._cohort_models[0].ipsi.state_dist_evo()
        drawn_diags = np.empty(
            shape=(num, self._cohort_models[0].ipsi.obs_list.shape[1] * 2),
            dtype=bool,
        )
        for cid in self.cohorts:
            cid_model = self._cohort_models[cid]
            drawn_ipsi_diags = utils.draw_diagnosis(
                diagnosis_times=drawn_diag_times[drawn_cohorts == cid],
                state_evolution=ipsi_evo,
                observation_matrix=cid_model.ipsi.observation_matrix(),
                possible_diagnosis=cid_model.ipsi.obs_list,
                rng=rng,
                seed=seed,
            )
            drawn_contra_diags = utils.draw_diagnosis(
                diagnosis_times=drawn_diag_times[drawn_cohorts == cid],
                state_evolution=cid_model.contra.state_dist_evo(),
                observation_matrix=cid_model.contra.observation_matrix(),
                possible_diagnosis=cid_model.contra.obs_list,
                rng=rng,
                seed=seed,
            )
            drawn_case_diags = np.concatenate(
                [drawn_ipsi_diags, drawn_contra_diags],
                axis=1,
            )
            drawn_diags[drawn_cohorts == cid] = drawn_case_diags

        # construct MultiIndex with "ipsi" and "contra" at top level to allow
        # concatenation of the two separate drawn diagnosis
        sides = ["ipsi", "contra"]
        modality_names = list(self.get_all_modalities().keys())
        lnl_names = list(self._cohort_models[0].ipsi.graph.lnls.keys())
        multi_cols = pd.MultiIndex.from_product([sides, modality_names, lnl_names])

        # reorder the column levels and thus also the individual columns to match the
        # LyProX format without mixing up the data
        dataset = pd.DataFrame(drawn_diags, columns=multi_cols)
        dataset = dataset.reorder_levels(order=[1, 0, 2], axis="columns")
        dataset = dataset.sort_index(axis="columns", level=0)
        dataset["tumor", "core", "t_stage"] = drawn_t_stages
        dataset["tumor", "core", "extension"] = np.isin(drawn_cohorts, self.ext_cohorts)
        dataset[COHORT_COL] = drawn_cohorts
        dataset["patient", "core", "diagnosis_time"] = drawn_diag_times

        return dataset
