from test_single_unified_model import main


if __name__ == "__main__":
    main(
        default_model="best_unified_no_phys_model.pth",
        default_output="without_physics_model_metrics.csv",
        model_label="Without physics constraint",
    )
