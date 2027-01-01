CREATE TABLE `flows` (
	`digest` text PRIMARY KEY NOT NULL,
	`provider` text NOT NULL,
	`session` text NOT NULL,
	`state` text NOT NULL,
	`verifier` text NOT NULL,
	`nonce` text NOT NULL,
	`attempts` integer DEFAULT 0 NOT NULL,
	`expires` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `flow_expiry` ON `flows` (`expires`);--> statement-breakpoint
CREATE TABLE `identities` (
	`provider` text NOT NULL,
	`subject` text NOT NULL,
	`owner` text NOT NULL,
	`created` integer NOT NULL,
	PRIMARY KEY(`provider`, `subject`),
	FOREIGN KEY (`owner`) REFERENCES `accounts`(`owner`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE UNIQUE INDEX `one_per_method` ON `identities` (`owner`,`provider`);--> statement-breakpoint
CREATE TABLE `limits` (
	`bucket` text PRIMARY KEY NOT NULL,
	`count` integer NOT NULL,
	`expires` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `limit_expiry` ON `limits` (`expires`);--> statement-breakpoint
CREATE TABLE `sessions` (
	`digest` text PRIMARY KEY NOT NULL,
	`owner` text NOT NULL,
	`provider` text NOT NULL,
	`subject` text NOT NULL,
	`created` integer NOT NULL,
	`expires` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `session_owner` ON `sessions` (`owner`);--> statement-breakpoint
CREATE INDEX `session_expiry` ON `sessions` (`expires`);--> statement-breakpoint
CREATE TABLE `sms_consent` (
	`id` text PRIMARY KEY NOT NULL,
	`subject` text NOT NULL,
	`version` text NOT NULL,
	`created` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `consent_time` ON `sms_consent` (`created`);